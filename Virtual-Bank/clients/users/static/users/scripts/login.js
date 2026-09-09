document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('signin-form');
  if (!form) return;

  // Named submit handler so we can remove it later without using arguments.callee
  const handleSubmit = async (e) => {
    e.preventDefault();
    const username = form.querySelector('input[name="username"]').value;
    const password = form.querySelector('input[name="password"]').value;

    try {
      console.log('API_BASE_URL:', window.API_BASE_URL);
      const apiUrl = `${window.API_BASE_URL}/auth/login/`;
      console.log('Making API call to:', apiUrl);

      const resp = await fetch(apiUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
        credentials: 'include',
      });

      console.log('API Response status:', resp.status);
      console.log('API Response ok:', resp.ok);

      if (!resp.ok) {
        console.error('API response not ok. Status:', resp.status);
        alert('API authentication failed');
        return;
      }

      const data = await resp.json();
      console.log('API Response data:', data);

      if (data.access) {
        console.log('Storing access token:', data.access);
        localStorage.setItem('access_token', data.access);
      } else {
        console.log('No access token in response. Available keys:', Object.keys(data));
      }

      // After storing token, submit the original form to authenticate client session
      form.removeEventListener('submit', handleSubmit);
      form.submit();
    } catch (err) {
      console.error('Login error details:', err);
      alert('Login error');
    }
  };

  form.addEventListener('submit', handleSubmit);
});
