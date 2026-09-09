```markdown
# Virtual Bank HTTP/2 API Low-and-Slow DoS Dataset

## Overview
This dataset contains network traffic captures (PCAP files) collected from a **Virtual Bank API environment** under both normal operation and controlled **low-and-slow Denial of Service (DoS)** attack conditions.

The dataset is designed for research and evaluation of **HTTP/2 low-and-slow DoS detection**, traffic analysis, and anomaly detection at the API/network layer.

---

## Traffic Labels
Each capture session is labeled as one of the following:

- **NORMAL**  
  Legitimate API traffic only, no malicious activity.

- **MIXED**  
  Legitimate API traffic mixed with a controlled low-and-slow DoS attack.

---

## Directory Structure
Each capture session is stored in a dedicated directory:

```

captures/
├── <session-id>-NORMAL/
│   └── api-traffic.pcap
└── <session-id>-MIXED/
├── api-traffic.pcap
└── README.md   # Attack description

```

Each **MIXED** directory contains a `README.md` describing the injected attack.

---

## Attack Scenarios (MIXED Only)

### Session 122100 – MIXED
- **Attack Type:** `delayed_finish`
- **Attacker IP:** `172.21.0.100`
- **Target Endpoint:** `POST /auth/login`

---

### Session 122309 – MIXED
- **Attack Type:** `delayed_finish`
- **Attacker IP:** `172.21.0.100`
- **Target Endpoint:** `POST /auth/login`

---

### Session 122915 – MIXED
- **Attack Type:** `slow_body`
- **Attacker IP:** `172.21.0.99`
- **Target Endpoint:** `PUT /auth/update`

---

### Session 122918 – MIXED
- **Attack Type:** `slow_body`
- **Attacker IP:** `172.21.0.99`
- **Target Endpoint:** `POST /deposits/create`

---

### Session 123116 – MIXED
- **Attack Type:** `slow_body`
- **Attacker IP:** `172.21.0.99`
- **Target Endpoint:** `POST /auth/login`

---

### Session 010100 – MIXED
- **Attack Type:** `idle_stream`
- **Attacker IP:** `172.21.0.98`
- **Target Endpoint:** `POST /auth/login`

## Traffic Characteristics
- **Format:** PCAP
- **Protocol:** HTTP/2
- **Layer:** API-level network traffic

---

## Notes
- NORMAL captures serve as clean baselines.
- MIXED captures combine real API usage with controlled low-and-slow DoS attacks.
```
