# Paid Models & Billing (Administrator Guide)

MindRouter can offer **premium models** that cost money to run: priced per
token, usable only via an admin-approved **paid key** tied to an institutional
billing account, metered per user per model in a durable ledger, and reported
monthly to a designated finance address.

Nothing is billable until an operator prices a model. A model with no price,
or no `is_paid` flag, behaves exactly as a free model.

---

## How it works

Four cooperating pieces:

1. **Model pricing** — an admin marks a model paid and sets its prompt and
   completion prices (USD per 1,000,000 tokens). A model is billable only when
   it is flagged paid **and** both prices are set.
2. **Paid keys** — a user requests that one of their existing keys become a
   paid key by supplying an institutional billing account code. An admin
   verifies the code exists and approves or denies. Only an approved paid key
   may call billable models.
3. **Usage ledger** — every paid completion writes one row to the `paid_usage`
   ledger with the token counts, the price in force at that moment
   (snapshotted), and the computed cost. This table is the source of truth for
   billing and is never touched by retention.
4. **Monthly billing report** — an automated email to one designated finance
   address summarizing each user's paid-model usage and charges for the month
   that just closed.

---

## Setting prices

**Admin → Models → (expand a model) → Pricing.**

- Toggle **Paid model** on.
- Enter the **Prompt $/1M** and **Completion $/1M** rates (USD per million
  tokens).
- Save.

A model is billable only when all three are set. A model flagged paid with a
missing price is **not** billable and behaves as free — this is deliberate, so
a half-configured model can never bill at zero or crash the ledger.

Pricing is a property of the model **name**, applied to every backend row that
serves it (the same convention as the capability overrides), so the gate and
the ledger never disagree about what a model costs.

---

## The paid-key flow

### User side

On the user dashboard, an active non-paid key has a **Request Paid Key**
button. The user picks that key, enters their **billing account code** (and
optional notes), and submits. The key shows a **Paid Pending** badge until an
admin acts. No key is paid until approved.

### Admin side

**Admin → Requests → Paid Key Requests.** Each pending request shows the
user, the designated key, the billing account code, and any notes. Verify the
code exists in your billing records, then **Approve** or **Deny** (with
optional review notes).

On approval, the designated key is marked paid and the billing account code is
recorded on it, in the same transaction. The inference gate then reads the
entitlement from the key alone — no join to the request table.

---

## Enforcement and quota

- A request for a billable model from a key that is **not** paid is refused
  with **403** before any queueing: *"This model requires a paid key."*
- Paid-model usage is **exempt from the token quota** — no budget gate, no
  quota deduction. The user pays per token instead of drawing down a budget,
  so an exhausted budget does not block paid use.
- **RPM limits and fair-share scheduling still apply** to paid requests,
  because the GPU is consumed either way.
- Aliases are resolved before the price check, so an alias of a paid model is
  not a bypass (and vice versa).

---

## The usage ledger

Every paid completion writes one `paid_usage` row: user, key, model, prompt /
completion / total tokens, the **price snapshot** (per-1M prompt and
completion), the computed **cost**, and the request UUID.

- The price is captured at completion, so a later price change never distorts
  a bill already incurred.
- The write is **idempotent on the request UUID** — the completion path
  retries (deadlock retries, worker restarts), and a retry never bills twice.
- The ledger is **not** touched by retention. The `requests` table's archived
  offsets are per-user / per-key / per-model only, with no user × model cross,
  so they cannot reconstruct a per-user per-model bill once request rows are
  deleted. The ledger rows survive indefinitely.

---

## The monthly billing report

**Admin → Billing.**

- **Enable monthly report**, set the **recipient** (the finance email) and the
  **send day** (1–28), and save.
- The report goes to that address on that day of each month, covering the
  calendar month that just closed.
- **Send report** (with an optional period and **Preview only**) sends or
  previews a report manually — useful for testing or a backfill.

The report is a per-user, per-model table of token counts and charges with a
grand total. Charges are summed from what was actually billed (the ledger's
snapshotted costs), never recomputed from current prices.

Duplicate sends are prevented by a compare-and-set watermark on the config row
`billing.last_sent_period`: among several workers that all see the same stale
watermark, exactly one claims the period and sends; the rest stand down. If
the send fails, the watermark is **restored** so the next cycle retries the
month rather than dropping it.

---

## Configuration reference

| Config key (app_config) | Meaning | Default |
|---|---|---|
| `billing.enabled` | Whether the monthly report runs | `false` |
| `billing.report_recipient` | Finance email address | — |
| `billing.report_day_of_month` | Day of month to send (1–28) | `1` |
| `billing.last_sent_period` | Watermark: last period sent ("YYYY-MM") | — |

SMTP for the report uses the same configuration as the rest of MindRouter's
email (`email.smtp_host` / `port` / `username` / `password`).

---

## Migrations

- **095** — `models.is_paid`, `models.price_per_million_prompt`,
  `models.price_per_million_completion`
- **096** — `paid_key_requests` table; `api_keys.is_paid`,
  `api_keys.billing_account_code`
- **097** — `paid_usage` ledger table
- **102** — ledger rows survive the deletion of their user; `paid_usage.billed_to`
  keeps the name and email

Run `alembic upgrade head` after upgrading.