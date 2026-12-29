# Device linking

Device linking lets a CLI or desktop app get a MindRouter API key without the
user copying one. The app requests a link, the user approves it in the browser,
and the app claims its key.

## Flow

1. The client calls `POST /api/v1/device-link/request`.
2. It opens the returned `approval_url` in a browser and keeps `device_code`
   to itself.
3. The user signs in if needed, checks the device details, and approves or
   denies the request.
4. The client polls `GET /api/v1/device-link/{approval_token}/status`.
5. When the status is `approved`, the client calls
   `POST /api/v1/device-link/{approval_token}/claim` and stores the key.

The user has one hour to review a request. After approval, the client has 15
minutes to claim the key.

## Client example

```python
import time
import webbrowser

import requests

BASE = "https://mindrouter.example.edu/api/v1/device-link"

link = requests.post(f"{BASE}/request", json={
    "device_name": "My laptop",
    "platform": "macos",
    "app_slug": "my-cli-tool",
}).json()
webbrowser.open(link["approval_url"])

while True:
    state = requests.get(f"{BASE}/{link['approval_token']}/status").json()["status"]
    if state != "pending":
        break
    time.sleep(3)

if state == "approved":
    claim = requests.post(
        f"{BASE}/{link['approval_token']}/claim",
        json={"device_code": link["device_code"]},
    )
    claim.raise_for_status()
    api_key = claim.json()["api_key"]  # returned once: store it now
```

## API

None of these endpoints need an API key.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /request` | `device_name`, `platform`, optional `client_version` and `app_slug` | `request_id`, `approval_token`, `approval_url`, `device_code`, `expires_at` |
| `GET /{approval_token}/status` | | `status`: `pending`, `approved`, `denied` or `expired` |
| `POST /{approval_token}/claim` | `device_code` | `api_key`, `expires_at` |

| Error | Meaning |
|---|---|
| 403 on `/request` | The app is not on the allowlist, or no `app_slug` was sent |
| 429 on `/request` | More than 10 requests in a minute from one address |
| 404 on `/claim` | Unknown request or wrong `device_code` |
| 409 on `/claim` | Not approved, or already claimed |
| 410 on `/claim` | Not claimed within 15 minutes of approval |
| 403 on `/claim` | The account is inactive or at its key limit |

## Restricting which apps can link

Manage the list at **Admin → Device Link Apps**.

- While the list is empty, any client can request a link.
- Once it has an app, every request must send the `app_slug` of an active app.

Clients report their own slug. The list controls which apps are supported; it
does not prove which app is asking.

## Security

- The key follows the user's group settings for expiry and key limit, and can be
  revoked from the dashboard like any other.
- The key is created when the client claims it. Its plaintext is never stored.
- The approval URL alone cannot claim a key. That needs `device_code`, which is
  sent only to the client that made the request.
- As with any device login, someone could send a user an approval link for
  their own device. The approval page shows the device details and tells the user
  to deny requests they did not start.
- Approvals, denials and issued keys are written to the admin audit log.

## Setup

1. Run `alembic upgrade head`.
2. Set `APP_BASE_URL`, which is used to build the approval URL.
3. Serve MindRouter over HTTPS.
