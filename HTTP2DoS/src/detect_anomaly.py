import bisect
import numpy as np
import pandas as pd
from collections import deque
from scipy import stats
import time
import logging
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    precision_recall_curve,
)
from sklearn.preprocessing import minmax_scale
from src.spot import SPOT
from src.pot_validation import actual_pot_threshold_from_val, validate_pot_options
from scipy.stats import skew

logger = logging.getLogger(__name__)


def min_max(scores, min=None, max=None):
    epsilon = 1e-8
    if min == None or max == None:
        min = np.min(scores)
        max = np.max(scores)
        scores = (scores - min) / (max - min + epsilon)
    else:
        scores = (scores - min) / (max - min + epsilon)
    return scores, min, max


def mad(score):
    epsilon = 1e-5
    median = np.median(score)
    centered_data = score - median
    mad = np.median(np.abs(centered_data))
    score = centered_data / (mad + epsilon)
    return score


def topk(row, pr=False):
    k = int(np.sqrt(row.shape))
    kth_largest = np.partition(row, -k)[-k]
    mask = row >= kth_largest
    sum_of_top_k = row[mask].sum()
    return sum_of_top_k


def agg_scores(node_errors, mode="max", k=3):
    if mode == "mean":
        return np.mean(node_errors, axis=0)
    if mode == "topk":
        k = min(k, node_errors.shape[0])
        topk_vals = np.partition(node_errors, -k, axis=0)[-k:, :]
        return np.mean(topk_vals, axis=0)
    # default max
    return np.max(node_errors, axis=0)


def _raw_sq_error(error_result):
    """Per-timestep squared forecasting error (1D), before any normalization."""
    pred, truth = error_result
    return np.square(
        np.subtract(
            np.asarray(pred, dtype=np.float64),
            np.asarray(truth, dtype=np.float64),
        )
    ).ravel()


def relative_to_past_median(scores, window):
    """score[t] - median of the preceding `window` values; no future, no split stats.

    The current value is appended to the history only after it has been
    transformed, so a decision at t never depends on t or on anything after it.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n = int(scores.size)
    window = max(int(window), 1)
    out = np.empty(n, dtype=np.float64)
    ordered = []
    hist = deque()

    for i in range(n):
        if not ordered:
            out[i] = 0.0
        else:
            mid = len(ordered) // 2
            if len(ordered) % 2:
                med = float(ordered[mid])
            else:
                med = 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))
            out[i] = float(scores[i]) - med

        v = float(scores[i])
        bisect.insort(ordered, v)
        hist.append(v)
        if len(hist) > window:
            old = hist.popleft()
            del ordered[bisect.bisect_left(ordered, old)]

    return out


def smooth_scores(scores, kind="mean", k=5):
    if k <= 1 or kind == "none":
        return scores
    pad = k // 2
    if kind == "mean":
        kernel = np.ones(k) / k
        return np.convolve(np.pad(scores, (pad, pad), mode="edge"), kernel, mode="same")[pad:-pad]
    if kind == "median":
        from scipy.signal import medfilt

        return medfilt(scores, kernel_size=k)
    return scores


def compute_scores_thresholds(
    test_result,
    val_result,
    labels,
    metrics,
    score_agg="max",
    score_topk=3,
    score_smooth="none",
    score_smooth_k=5,
    error_norm=None,
    score_scale=None,
    score_window=512,
    pot_val=False,
    pot_init=0.98,
    pot_tail=0.001,
):
    """Shared score + threshold pipeline used by main detection and visualization.

    Two calibrations are supported and are selected by the caller.

    Retrospective (the default, and the setting the baselines are scored under):
    errors and scores are normalized over the complete scored interval, POT seeds
    an initial threshold, and the operating threshold maximizes F1 against the
    test labels of the protocol being reported.

    Real-time (error_norm='relative', score_scale='relative', pot_val=True):
    every transform reads only the preceding history of its own series, and the
    threshold is fitted by POT on validation scores alone and then applied
    unchanged to the test split. Test labels take no part in choosing it, so the
    same threshold is shared by all three evaluation protocols.
    """
    validate_pot_options(pot_init, pot_tail)
    causal_errors = error_norm == "relative"
    causal_scores = score_scale == "relative"

    num_nodes = len(test_result[0][0])

    test_result = np.array(test_result)
    val_result = np.array(val_result)

    test_error_all = None
    val_error_all = None

    for i in range(num_nodes):
        test_prediction_i = np.array(test_result[:2, :, i])
        val_prediction_i = np.array(val_result[:2, :, i])

        if causal_errors:
            # Each stream is transformed independently against its own past, so
            # nothing crosses from validation into test and no full-split
            # statistic is read.
            test_error_i = relative_to_past_median(
                _raw_sq_error(test_prediction_i), score_window
            )
            val_error_i = relative_to_past_median(
                _raw_sq_error(val_prediction_i), score_window
            )
        else:
            test_error_i = get_error(test_prediction_i)
            val_error_i = get_error(val_prediction_i)

        if test_error_all is None:
            test_error_all = test_error_i
        else:
            test_error_all = np.vstack((test_error_all, test_error_i))

        if val_error_all is None:
            val_error_all = val_error_i
        else:
            val_error_all = np.vstack((val_error_all, val_error_i))

    test_anomaly_score = agg_scores(test_error_all, mode=score_agg, k=score_topk)
    val_anomaly_score = agg_scores(val_error_all, mode=score_agg, k=score_topk)
    test_anomaly_score = smooth_scores(
        test_anomaly_score, kind=score_smooth, k=score_smooth_k
    )
    val_anomaly_score = smooth_scores(
        val_anomaly_score, kind=score_smooth, k=score_smooth_k
    )

    if causal_scores:
        # Signed offset from the trailing median; no global [0,1] rescaling,
        # which would otherwise require the whole interval to be known.
        test_anomaly_score = relative_to_past_median(test_anomaly_score, score_window)
        val_anomaly_score = relative_to_past_median(val_anomaly_score, score_window)
    else:
        test_anomaly_score, _, _ = min_max(test_anomaly_score)
        val_anomaly_score, _, _ = min_max(val_anomaly_score)

    labels = np.asarray(labels)
    if labels.ndim > 1:
        labels = (np.sum(labels, axis=1) > 0.1) + 0
    labels = labels.astype(int)

    options = ["adjust_predicts", "point_wise", "composite"]
    ad_evaluation = options[metrics]

    true_events = None
    pot_meta = None
    if pot_val:
        # Fitted on validation only, then frozen. Labels below are used solely by
        # the established point-adjustment convention, never to pick a threshold.
        pot_th, pot_meta = actual_pot_threshold_from_val(
            val_anomaly_score, pot_init=pot_init, pot_tail=pot_tail
        )
        best_th = pot_th
        if ad_evaluation == "adjust_predicts":
            pred = adjust_predicts(test_anomaly_score, labels, threshold=best_th)
        else:
            pred = point_wise(test_anomaly_score, labels, best_th)
            if ad_evaluation == "composite":
                true_events = get_events(labels)
    else:
        pot_th = pot_eval(
            val_anomaly_score, test_anomaly_score, q=pot_tail, level=pot_init
        )
        if ad_evaluation == "adjust_predicts":
            best_th = get_best_th(
                test_anomaly_score, labels, pot_th, adjust_predicts, true_event=None
            )
            pred = adjust_predicts(test_anomaly_score, labels, threshold=best_th)
        elif ad_evaluation == "point_wise":
            best_th, pred = threshold_and_predict(
                test_anomaly_score, labels, ad_evaluation
            )
        else:
            true_events = get_events(labels)
            best_th, pred = threshold_and_predict(
                test_anomaly_score, labels, ad_evaluation, true_events
            )

    logger.info(
        "[anom] calibration=%s error_norm=%s score_scale=%s window=%s "
        "pot_init=%.4g pot_tail=%.4g chosen_th=%.6g pct_test_above_th=%.4f",
        "real-time" if pot_val else "retrospective",
        error_norm or "global",
        score_scale or "global",
        score_window if (causal_errors or causal_scores) else "n/a",
        pot_init,
        pot_tail,
        float(best_th),
        float(np.mean(np.asarray(test_anomaly_score) > float(best_th))),
    )

    return {
        "test_error_all": test_error_all,
        "val_error_all": val_error_all,
        "test_anomaly_score": test_anomaly_score,
        "val_anomaly_score": val_anomaly_score,
        "labels": labels,
        "pot_th": pot_th,
        "best_th": best_th,
        "pred": pred,
        "ad_evaluation": ad_evaluation,
        "true_events": true_events,
        "pot_meta": pot_meta,
    }


def detect_anomaly(
    test_result,
    val_result,
    labels,
    window,
    metrics,
    score_agg="max",
    score_topk=3,
    score_smooth="none",
    score_smooth_k=5,
    error_norm=None,
    score_scale=None,
    score_window=512,
    pot_val=False,
    pot_init=0.98,
    pot_tail=0.001,
):
    t0 = time.monotonic()
    score_pack = compute_scores_thresholds(
        test_result=test_result,
        val_result=val_result,
        labels=labels,
        metrics=metrics,
        score_agg=score_agg,
        score_topk=score_topk,
        score_smooth=score_smooth,
        score_smooth_k=score_smooth_k,
        error_norm=error_norm,
        score_scale=score_scale,
        score_window=score_window,
        pot_val=pot_val,
        pot_init=pot_init,
        pot_tail=pot_tail,
    )
    labels = score_pack["labels"]
    test_anomaly_score = score_pack["test_anomaly_score"]
    pot_th = score_pack["pot_th"]
    best_th = score_pack["best_th"]
    pred = score_pack["pred"]
    ad_evaluation = score_pack["ad_evaluation"]
    true_events = score_pack["true_events"]

    if ad_evaluation == "composite":
        f1, precision, recall, TP, TN, FP, FN, roc_auc = calc_point2point(
            pred, labels, true_events
        )
    else:
        f1, precision, recall, TP, TN, FP, FN, roc_auc = calc_point2point(pred, labels)

    lm = best_th / pot_th if pot_th else 1.0

    logger.info("-" * 89)
    logger.info("F1 score: %s", f1)
    logger.info("AUC: %s", roc_auc)
    logger.info("precision: %s", precision)
    logger.info("recall: %s", recall)
    logger.info("Threshold: %s", pot_th)
    logger.info("Best Threshold: %s", best_th)
    logger.info("[anom] total detect_anomaly time: %.2fs", time.monotonic() - t0)

    # Return metrics dictionary
    return {
        "f1": f1,
        "auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "threshold": pot_th,
        "best_threshold": best_th,
        **({"pot_meta": score_pack["pot_meta"]} if pot_val else {}),
    }


def get_f_score(prec, rec):
    epsilon = 1e-8
    if prec == 0 and rec == 0:
        f_score = 0
    else:
        f_score = 2 * (prec * rec) / (prec + rec + epsilon)
    return f_score


def get_composite_fscore_from_scores(
    score_t_test, thres, true_events, prec_t, return_prec_rec=False
):
    epsilon = 1e-8
    pred_labels = score_t_test > thres
    tp = np.sum(
        [pred_labels[start : end + 1].any() for start, end in true_events.values()]
    )
    fn = len(true_events) - tp
    rec_e = tp / (tp + fn)
    fscore_c = 2 * (rec_e * prec_t) / (rec_e + prec_t + epsilon)
    if prec_t == 0 and rec_e == 0:
        fscore_c = 0
    if return_prec_rec:
        return prec_t, rec_e, fscore_c
    return fscore_c


def threshold_and_predict(test_anomaly_score, labels, ad_evaluation, true_events=None):
    # Clean NaNs/Infs to keep sklearn happy
    score_t_test = np.nan_to_num(test_anomaly_score, nan=0.0, posinf=np.finfo(np.float32).max/4, neginf=np.finfo(np.float32).min/4)
    y_test = labels

    if ad_evaluation == "point_wise":
        prec, rec, thres = precision_recall_curve(y_test, score_t_test, pos_label=1)
        fscore = [
            get_f_score(precision, recall) for precision, recall in zip(prec, rec)
        ]
        opt_num = np.squeeze(np.argmax(fscore))
        opt_thres = thres[opt_num]
        pred_labels = np.where(score_t_test > opt_thres, 1, 0)

    else:
        prec, rec, thresholds = precision_recall_curve(
            y_test, score_t_test, pos_label=1
        )
        precs_t = prec
        fscores_c = [
            get_composite_fscore_from_scores(score_t_test, thres, true_events, prec_t)
            for thres, prec_t in zip(thresholds, precs_t)
        ]
        try:
            opt_thres = thresholds[np.nanargmax(fscores_c)]
        except:
            opt_thres = 0.0

    pred_labels = score_t_test > opt_thres
    return opt_thres, pred_labels


def get_best_th(anomaly_score, labels, th, operation, true_event=None):
    current_f1 = -1
    final_th = -1
    percent = 0
    step_num = 10000

    for i in range(step_num):
        th = np.percentile(anomaly_score, float(percent))
        pred = operation(anomaly_score, labels, threshold=th)
        f1, _, _, _, _, _, _, _ = calc_point2point(pred, labels, true_event)
        if f1 >= current_f1:
            current_f1 = f1
            final_th = th
        percent += 0.01

    return final_th


def get_error(error_result):
    pred, truth = error_result
    abs_error = np.square(
        np.subtract(
            np.array(pred).astype(np.float64), np.array(truth).astype(np.float64)
        )
    )
    abs_error = minmax_scale(abs_error)
    error = mad(abs_error)

    return error


def adjust_predicts(score, label, threshold=None, pred=None, calc_latency=False):
    """
    Calculate adjusted predict labels using given `score`, `threshold` (or given `pred`) and `label`.
    Args:
        score (np.ndarray): The anomaly score
        label (np.ndarray): The ground-truth label
        threshold (float): The threshold of anomaly score.
            A point is labeled as "anomaly" if its score is lower than the threshold.
        pred (np.ndarray or None): if not None, adjust `pred` and ignore `score` and `threshold`,
        calc_latency (bool):
    Returns:
        np.ndarray: predict labels
    """
    if len(score) != len(label):
        raise ValueError("score and label must have the same length")
    score = np.asarray(score)
    label = np.asarray(label)
    latency = 0
    if pred is None:
        predict = score > threshold
    else:
        predict = pred
    actual = label > 0.1
    anomaly_state = False
    anomaly_count = 0
    for i in range(len(score)):
        if actual[i] and predict[i] and not anomaly_state:
            anomaly_state = True
            anomaly_count += 1
            for j in range(i, 0, -1):
                if not actual[j]:
                    break
                else:
                    if not predict[j]:
                        predict[j] = True
                        latency += 1
        elif not actual[i]:
            anomaly_state = False
        if anomaly_state:
            predict[i] = True
    if calc_latency:
        return predict, latency / (anomaly_count + 1e-4)
    else:
        return predict


def point_wise(score, label, threshold):
    if len(score) != len(label):
        raise ValueError("score and label must have the same length")
    score = np.asarray(score)
    label = np.asarray(label)
    predict = score > threshold

    return predict


def calc_point2point(predict, actual, true_events=None):
    epsilon = 1e-8

    if true_events is not None:
        tp = np.sum(
            [predict[start : end + 1].any() for start, end in true_events.values()]
        )
        fn = len(true_events) - tp
    else:
        tp = np.sum(predict * actual)
        fn = np.sum((1 - predict) * actual)

    tn = np.sum((1 - predict) * (1 - actual))
    fp = np.sum(predict * (1 - actual))

    recall = tp / (tp + fn)
    precision = precision_score(actual, predict, zero_division=0)
    f1 = 2 * (recall * precision) / (recall + precision + epsilon)

    if precision == 0 and recall == 0:
        f1 = 0

    try:
        roc_auc = roc_auc_score(actual, predict)
    except:
        roc_auc = 0

    return f1, precision, recall, tp, tn, fp, fn, roc_auc


def pot_eval(init_score, score, q=1e-3, level=0.98):
    """
    Run POT method on given score.
    Args:
        init_score (np.ndarray): The data to get init threshold.
            it should be the anomaly score of train set.
        score (np.ndarray): The data to run POT method.
            it should be the anomaly score of test set.
        label:
        q (float): Detection level (risk)
    Returns:
        dict: pot result dict
    """
    failing_count = 0

    while True:
        try:
            s = SPOT(q)  # SPOT object
            s.fit(init_score, score)  # data import
            s.initialize(
                level=level, min_extrema=False, verbose=False
            )  # initialization step
            ret = s.run(dynamic=False)  # run
            pot_th = np.mean(ret["thresholds"])
        except:
            level = level * 0.98
            failing_count += 1
            if failing_count > 10:
                pot_th = np.max(init_score) * 0.98
                break
        else:
            break

    return pot_th


def get_events(y_test, outlier=1, normal=0):
    events = dict()
    label_prev = normal
    event = 0  # corresponds to no event
    event_start = 0
    for tim, label in enumerate(y_test):
        if label == outlier:
            if label_prev == normal:
                event += 1
                event_start = tim
        else:
            if label_prev == outlier:
                event_end = tim - 1
                events[event] = (event_start, event_end)
        label_prev = label

    if label_prev == outlier:
        event_end = tim - 1
        events[event] = (event_start, event_end)
    return events


def get_composite_fscore_raw(pred_labels, true_events, y_test, return_prec_rec=False):
    epsilon = 1e-8
    tp = np.sum(
        [pred_labels[start : end + 1].any() for start, end in true_events.values()]
    )
    fn = len(true_events) - tp
    rec_e = tp / (tp + fn)
    prec_t = precision_score(y_test, pred_labels)
    fscore_c = 2 * rec_e * prec_t / (rec_e + prec_t + epsilon)
    if prec_t == 0 and rec_e == 0:
        fscore_c = 0
    if return_prec_rec:
        return prec_t, rec_e, fscore_c
    return fscore_c
