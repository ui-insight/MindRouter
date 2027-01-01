# MindRouter SSO Configuration (Administrator Guide)

**Last updated: 2027-01-01**

> **The installer does this for you.** On a host installed with it, run
> `./install.sh` and choose 2, *Sign-in and groups*. It shows what to register at
> your provider, asks for the values and checks them, writes `.env` and restarts
> the app. If anything fails, the previous settings are put back. A new install
> asks about sign-in as well, and `--sso --non-interactive` does it without questions. See
> [installer.md](installer.md#sign-in-and-groups).
>
> This guide is for installs made by hand, and for everything the installer does
> not ask about: default groups, button names, app roles, SAML keys and attribute
> names, and switching a provider off.

It covers single sign-on for the MindRouter dashboard, and is grounded in the
actual implementation:

- Settings: `backend/app/settings.py` (the `azure_ad_*`, `google_sso_*`,
  `oidc_sso_*`, `saml_*` fields and the `*_enabled` properties)
- Provider registry + routes: `backend/app/dashboard/sso/registry.py`
- OIDC driver (Google + generic): `backend/app/dashboard/sso/oidc.py`
- SAML 2.0 SP driver: `backend/app/dashboard/sso/saml.py`
- Shared JIT provisioning: `backend/app/dashboard/sso/base.py`
- Legacy Azure AD driver (own routes, shared linking rule as of 2.9.0):
  `backend/app/dashboard/azure_auth.py`

## Overview

- **Providers are enabled purely by environment variables.** There is no admin-UI
  toggle. A provider is "on" when its required variables are set (see the
  per-provider enablement rules below); it is "off" when they are unset. No code
  changes or feature flags involved.
- **Any subset can be enabled simultaneously.** Azure AD, Google, generic OIDC,
  and SAML are independent. The login page renders **one button per enabled
  provider**, in this fixed order: Azure AD, SAML, generic OIDC, Google.
- **Local username/password accounts are always available.** SSO never disables
  the local login form; SSO buttons appear alongside it.
- **Config is process-level.** `get_settings()` is `@lru_cache`d — each worker
  reads the environment once at startup. OIDC discovery documents and SAML IdP
  metadata are also cached in-process (1 hour TTL, per worker). After changing
  any SSO env var, **restart the app** (see
  [Deployment reminder](#deployment-reminder)); do not expect a live reload.

Enablement rules (from the `settings.py` properties):

| Provider | Enabled when |
|---|---|
| Azure AD | `AZURE_AD_CLIENT_ID` **and** `AZURE_AD_TENANT_ID` set (secret is still required for the token exchange to succeed) |
| Google | `GOOGLE_SSO_CLIENT_ID` **and** `GOOGLE_SSO_CLIENT_SECRET` set |
| Generic OIDC | `OIDC_SSO_ISSUER` **and** `OIDC_SSO_CLIENT_ID` **and** `OIDC_SSO_CLIENT_SECRET` set |
| SAML | `SAML_SP_ENTITY_ID` **and** (`SAML_IDP_METADATA_URL` **or** all three of `SAML_IDP_ENTITY_ID` / `SAML_IDP_SSO_URL` / `SAML_IDP_X509_CERT`) set |

---

## Azure AD / Entra ID

The original MindRouter SSO provider. It keeps its own routes in
`azure_auth.py`, its own `azure_oid` identity column, and its `jobTitle` group
mapping, and appears in the new registry only as a login-button descriptor.

**Changed in 2.9.0:** its email-linking fallback now enforces the same
unclaimed-account-only rule as the shared driver (see *JIT provisioning and
account linking*). The one difference an operator can notice: an Azure login
whose email matches an account carrying a **different** `azure_oid` is now
refused (logged as `sso_email_link_refused`) instead of silently rebinding that
account to the new object id. This is rare — the Entra object id is stable.
Genuinely unclaimed accounts (no `azure_oid`, no `sso_provider` — e.g. local
password accounts) still link exactly as before.

**Routes:** `GET /login/azure` (start), `GET /login/azure/authorized` (callback).

**IdP-side setup** at <https://entra.microsoft.com>, by somebody with the role
*Cloud Application Administrator*:

1. **Entra ID → App registrations → New registration.** Any name; supported
   accounts: *Single tenant only*.
2. **Authentication → Add Redirect URI → Web:**
   `https://<your-mindrouter-host>/login/azure/authorized`, exactly.
3. **API permissions → Grant admin consent.** A new registration already has the
   one permission that is needed, delegated Microsoft Graph `User.Read`. Add no
   other. (The driver requests the scopes `openid profile email User.Read` and
   reads the profile from `https://graph.microsoft.com/v1.0/me`.)
4. **Certificates & secrets → New client secret.** Copy the column **Value** at
   once: it is shown only now. The *Secret ID* next to it is not the secret.
   Write down when it expires.
5. **Overview** has the two IDs.

**MindRouter-side env vars:**

```bash
AZURE_AD_CLIENT_ID=<application (client) id>
AZURE_AD_CLIENT_SECRET=<client secret value>
AZURE_AD_TENANT_ID=<directory (tenant) id>
AZURE_AD_REDIRECT_URI=https://<your-mindrouter-host>/login/azure/authorized
```

Unlike the newer providers, the Azure redirect URI is **not** derived from the
request — `AZURE_AD_REDIRECT_URI` must be set to the full absolute URL and must
match the app registration exactly.

**Group mapping via job title** (Azure-only behavior, in
`_map_job_title_to_group()`): for a brand-new user, the Graph `jobTitle` is
matched case-insensitively — contains "student" → group `students`, contains
"faculty" or "professor" → `faculty`, contains "staff" → `staff`; anything else
(or no title) → `AZURE_AD_DEFAULT_GROUP` (default `other`). The group name also
maps to the user's role (`students`→STUDENT, `faculty`→FACULTY, `staff`→STAFF,
`admin`→ADMIN). Graph `department` and `officeLocation` populate the user's
department/college fields. Rules for Entra groups, if you switch them on, go
before the job title.

### When the client secret expires

Nobody can sign in with Entra any more: after signing in at Microsoft, people
come back to the login page with "Failed to exchange authorization code". The
app's log has the reason as a number:

```bash
docker compose logs app | grep sso_code_refused
# ... sso_code_refused provider=azure status=401 error=invalid_client error_codes=7000222
```

`7000222` means that the secret has expired, and `7000215` that it is wrong,
usually because the *Secret ID* was entered instead of the *Value*. Other
numbers: `https://login.microsoftonline.com/error?code=<number>`.

Make a new secret (step 4 above). Then run `./install.sh`, choose 2 and then 1,
and press Enter at the two IDs. By hand, change `AZURE_AD_CLIENT_SECRET` in `.env` and
[restart the app](#deployment-reminder). People who are signed in stay signed in.

### Entra groups and MindRouter groups

MindRouter's own groups always hold the limits and rights: token budget, RPM
limit, priority, administrator. What you can choose is who decides which person
is in which of them. That is set under **Admin → Groups → Change**, or with the
admin API, and takes effect without a restart. The installer can enter the first
rules when it sets up Entra. Nothing in Entra and nothing in the `.env` file
changes this setting.

| Who decides | What happens |
|---|---|
| **MindRouter** (the default) | Entra groups are not used, and Entra is not asked about them. A new person gets a group from the job title, or the default group. After that only an administrator changes it. |
| **Entra rules, with exceptions** | People who fit a rule get its group each time they sign in. A group chosen by an administrator stays. If no rule fits, MindRouter decides as above; someone a rule had placed then gets a group from the job title again, or the default group. |
| **Entra rules only** | Everyone who signs in with Entra gets the group of the first fitting rule, or the default group. Administrators cannot make exceptions, except for administrators and auditors. |

You can switch back at any time. A group an administrator chose for a person is
remembered while only Entra rules decide, and comes back at the next sign-in
after you switch back. Otherwise everybody keeps the group they have.

**A rule** says: people in this Entra group, or with this app role, get that
MindRouter group. The first rule in the list that fits decides, so put the group
with the highest limits at the top.

- **Entra group:** enter its *Object ID* from the group's overview in the Entra
  admin center, not its name. Members of nested groups count. No new permission
  is needed: `User.Read`, from the setup above, lets MindRouter ask whether the
  person who is signing in is in a given group. Do not add `Group.Read.All`. At
  most 20 rules can name a group.
- **App role:** create the role in MindRouter's app registration (*App roles*),
  assign people to it under *Enterprise applications → your app → Users and
  groups*, and enter the role's *Value*. Assigning a whole group to a role needs
  Entra ID P1 or P2, and nested groups do not count.

Administrator and auditor rights are never given or taken away by a rule. A rule
cannot point to such a group, a group with rules cannot get these rights, and
nobody is moved out of one. A group into which a rule has put people cannot get
them either, also after the rule is deleted, unless an administrator had chosen
the group for each of these people, too. Use separate groups for administrators
and auditors.

> **Use only Entra groups whose members are controlled by administrators.**
> Whoever can join the group, or owns it, can give out the limits of the
> MindRouter group. Self-service groups and groups that anyone may join are not
> suitable.

**Switching over without surprises:**

1. Add the rules. They do nothing yet.
2. Switch on **Try the rules**. Entra is now asked at each sign-in and the
   answer is noted, but nobody is moved.
3. After some days, look at **What each choice would do**. It counts who would
   stay and who would move under each choice, and lists the people who would.
   "Not known yet" are people who have not signed in since the newest rule.
   "Nobody yet" next to a rule usually means a wrong ID.
4. Choose who decides. Nobody moves before their next sign-in.

**When does a change in Entra arrive?** At the person's next sign-in to the
MindRouter website; a session lasts up to 7 days. Until then the person keeps the
present group, and API keys keep working with its limits. Someone who only uses
API keys, a [registered application](registered-apps.md) or a local MindRouter
password is not asked about. To take access away at once, deactivate the account
under **Admin → Users**.

**When Entra does not answer** within 5 seconds, or only in part, the person is
signed in as usual and keeps the present group; a new person gets the group
MindRouter would give, or the default group under *Entra rules only*. The page
then shows how many sign-ins were affected and why. If Entra refuses the ID in
one rule, because it was mistyped or the group was deleted, the other rules go on
working and that rule counts for each person as it did the last time. So nobody
loses a group over it, and nobody new gets one, until you correct or delete the
rule. If Entra refuses the IDs of all rules for groups, its answer counts as
missing, and nobody is moved by a rule for an app role either.

Each move is in the admin audit log (`user.group_at_sign_in`) with the rule that
decided it, and each change of the setting too (`group_assignment.update`).
MindRouter stores only which of its rules fit a person. It does not read or store
a person's other Entra groups.

The rules need a registration for one organization: `AZURE_AD_TENANT_ID` must be
your tenant, not `common`, `organizations` or `consumers`. With one of those,
Entra is not asked and nobody is moved. The rules apply only to
people who sign in with Entra, not to local accounts or other providers.

**Admin API:**

```bash
# The setting, its rules, and how many people fitted each
curl https://<your-mindrouter-host>/api/admin/group-assignment -H "Authorization: Bearer $ADMIN_KEY"

# Add rules and try them. "rules" replaces the whole list.
curl -X PUT https://<your-mindrouter-host>/api/admin/group-assignment \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"trial": true, "rules": [
        {"kind": "group", "value": "1a2b3c4d-0000-0000-0000-000000000000", "group": "faculty", "label": "AI Faculty"},
        {"kind": "role", "value": "ai.staff", "group": "staff"}]}'

# What would each choice do, and who would move? ("group_then": null = by the job title, which is not stored)
curl "https://<your-mindrouter-host>/api/admin/group-assignment/preview?decided_by=both" -H "Authorization: Bearer $ADMIN_KEY"

# Switch: "mindrouter", "both" or "entra"
curl -X PUT https://<your-mindrouter-host>/api/admin/group-assignment \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" -d '{"decided_by": "both"}'
```

Send the `revision` you read along with a change, and it is refused with 409 if
somebody else changed the setting since. For one person, `PATCH
/api/admin/users/{id}` with `group_id` chooses a group, and with
`"pinned_group_id": null` gives the decision back to the rules. A client that reads a
person, changes something else and sends everything back chooses nothing; if the
group was decided anew in between, it gets a 409. Under *Entra rules
only* such a choice is refused with 409, except for administrator and auditor
groups and while Entra cannot be asked. To empty a group by hand, switch to *Entra
rules, with exceptions* for that time.

---

## Google

OIDC authorization-code flow against `https://accounts.google.com` (hard-coded
issuer), handled by the shared driver in `sso/oidc.py`.

**Routes:** `GET /login/google`, `GET /login/google/authorized`.

**IdP-side setup** at <https://console.cloud.google.com>, menu **Google Auth
Platform**:

1. **Audience:** *Internal* if everybody has an account in your Google Workspace,
   otherwise *External*.
2. **Clients → Create client → Web application.** Authorized redirect URI:
   `https://<your-mindrouter-host>/login/google/authorized`. Google does not
   accept an IP address there.
3. Copy the client ID and the client secret at once. Google does not show the
   secret in full again.

> **Set `GOOGLE_SSO_HOSTED_DOMAIN` to your Google Workspace domain.** When it is
> empty, everybody in the world who has a Google account can sign in and gets a
> MindRouter account with the limits of the default group.

**MindRouter-side env vars:**

```bash
GOOGLE_SSO_CLIENT_ID=<client id>.apps.googleusercontent.com
GOOGLE_SSO_CLIENT_SECRET=<client secret>
# Optional — defaults to <APP_BASE_URL>/login/google/authorized:
GOOGLE_SSO_REDIRECT_URI=https://<your-mindrouter-host>/login/google/authorized
# Only this Google Workspace domain may sign in (empty: everybody with a Google account):
GOOGLE_SSO_HOSTED_DOMAIN=example.edu
GOOGLE_SSO_DEFAULT_GROUP=other
```

`GOOGLE_SSO_HOSTED_DOMAIN` does two things: it passes `hd=<domain>` on the
authorization request (Google pre-filters the account picker) **and** the
callback rejects any profile whose `hd` claim does not match — so it is
enforced server-side, not just cosmetically. Sign-in is rejected when the IdP
sends `email_verified` and it is not true (string forms like `"false"` count as
unverified); an IdP that omits the claim entirely is trusted.

The login button is always labeled **"Sign in with Google"**.

---

## Generic OIDC (Okta, Keycloak, Auth0, ...)

Any spec-compliant OIDC IdP works. Endpoints are taken from the issuer's
discovery document at `<issuer>/.well-known/openid-configuration` (fetched at
first login, cached in-process for 1 hour) — you never configure token/authorize
URLs by hand. Identity comes from the IdP's `userinfo` endpoint, so the IdP must
publish one (all mainstream IdPs do).

**Routes:** `GET /login/oidc`, `GET /login/oidc/authorized`.

**IdP-side setup:**

1. Register a confidential **Web** client (authorization-code grant).
2. Redirect/callback URI: `https://<your-mindrouter-host>/login/oidc/authorized`.
3. Ensure the client can request scopes `openid profile email` (or adjust
   `OIDC_SSO_SCOPES`).

**MindRouter-side env vars:**

```bash
OIDC_SSO_ISSUER=https://idp.example.edu/realms/campus   # issuer base URL, no trailing slash needed
OIDC_SSO_CLIENT_ID=<client id>
OIDC_SSO_CLIENT_SECRET=<client secret>
# Optional — defaults to <APP_BASE_URL>/login/oidc/authorized:
OIDC_SSO_REDIRECT_URI=https://<your-mindrouter-host>/login/oidc/authorized
OIDC_SSO_DISPLAY_NAME=Okta          # login button reads "Sign in with <this>"
OIDC_SSO_SCOPES="openid profile email"
OIDC_SSO_DEFAULT_GROUP=other
```

Claims used: `sub` (stable subject), `email` (required; rejected if
`email_verified` is present and not true — string forms like `"false"` count as unverified), `name` (display name),
`preferred_username` (username hint for the generated local username).

## InCommon via CILogon (recommended InCommon path)

MindRouter's recommended way to accept **InCommon federation** logins
(university Shibboleth accounts nationwide) is **CILogon**, which acts as an
OIDC gateway in front of the whole federation. You configure MindRouter's
generic OIDC provider against CILogon — no SAML metadata exchange, no
per-campus registration:

1. Register an OIDC client at **cilogon.org** (CILogon client registration).
   Callback URL: `https://<your-mindrouter-host>/login/oidc/authorized`.
2. Configure:

```bash
OIDC_SSO_ISSUER=https://cilogon.org
OIDC_SSO_CLIENT_ID=cilogon:/client_id/<...>
OIDC_SSO_CLIENT_SECRET=<secret>
OIDC_SSO_DISPLAY_NAME=InCommon
OIDC_SSO_DEFAULT_GROUP=other
```

Users pick their home institution on the CILogon page, authenticate at their
campus IdP, and come back with standard OIDC claims (`sub` is a stable
`http://cilogon.org/serverA/users/...` identifier). If you need direct SAML to a
single campus IdP instead, use the native SAML provider below.

---

## Native SAML 2.0 (Shibboleth IdP, ADFS)

A single-IdP SAML SP built on **python3-saml**, for deployments that must speak
SAML directly (campus Shibboleth IdP, ADFS) rather than going through CILogon.

**Routes:**

| Route | Purpose |
|---|---|
| `GET /login/saml` | SP-initiated AuthnRequest redirect to the IdP (HTTP-Redirect binding) |
| `POST /login/saml/acs` | Assertion Consumer Service (HTTP-POST binding) |
| `GET /saml/metadata` | SP metadata XML — give this URL (or its output) to the IdP admin |

**SP characteristics** (from `build_saml_settings()`): strict mode, assertions
must be signed (`wantAssertionsSigned: true`) while a message-level signature is
**not** required (`wantMessagesSigned: false`), requested NameID format is
`urn:oasis:names:tc:SAML:2.0:nameid-format:persistent`. The request adapter
derives scheme and host from `APP_BASE_URL` rather than from
`X-Forwarded-Proto` / `X-Forwarded-Host` — precisely so a client-supplied
forwarded host cannot relax the Destination/Recipient validation that
python3-saml performs against that value. (When `APP_BASE_URL` is blank there is
no header-derived fallback: the login is refused with an error banner and
`sso_app_base_url_missing` in the log.)

> **Decide first: do you need an SP key pair?** Without one MindRouter cannot
> decrypt encrypted assertions or sign AuthnRequests, and its metadata carries
> no `<KeyDescriptor>`. Stock Shibboleth **encrypts assertions by default**, so
> most campus IdPs need you to either supply a key pair (below) or turn
> encryption off for this SP. If encryption stays on and you have no key pair,
> the login fails **at the IdP** — no response is ever POSTed to MindRouter, so
> **nothing appears in MindRouter's logs**; check the IdP's.
>
> There is still **no Single Logout (SLO)** endpoint, and login is
> SP-initiated only.
>
> **At an InCommon member institution, CILogon is the easier path** (see the
> CILogon section above): same campus IdP over OIDC, no metadata exchange and
> no key material to manage.

### SAML SP key pair (optional)

Generate a **self-signed, long-lived** pair. This is *not* your web server's
TLS certificate and must not come from a public CA — in SAML the trust comes
from the certificate registered in the IdP's or federation's metadata, so a
short-lived CA cert just forces needless metadata re-exchanges.

```bash
openssl req -x509 -newkey rsa:3072 -nodes -days 3650 \
  -keyout sp.key -out sp.crt \
  -subj "/CN=<your-mindrouter-host>"
```

Point the settings at the files (mount them into the container) or paste the
PEM inline — a single-line `.env` value may use `\n` escapes:

```bash
SAML_SP_X509_CERT=/etc/mindrouter/saml/sp.crt
SAML_SP_PRIVATE_KEY=/etc/mindrouter/saml/sp.key
# Both require the pair above:
# Publishes the ENCRYPTION KeyDescriptor and requires encrypted assertions.
# Set this if your IdP encrypts (Shibboleth does by default).
SAML_WANT_ASSERTIONS_ENCRYPTED=true
SAML_AUTHN_REQUESTS_SIGNED=true       # sign our AuthnRequests
```

With a cert configured, `/saml/metadata` publishes a **signing**
`<KeyDescriptor>` — what a federation registrar expects and what lets the IdP
verify our signatures. The **encryption** `<KeyDescriptor>`, which is what an
IdP reads in order to encrypt assertions *to* this SP, is published only when
`SAML_WANT_ASSERTIONS_ENCRYPTED=true`: python3-saml derives it from that flag
rather than from the presence of a certificate. So for an encrypting IdP, set
both the key pair **and** that flag, then re-export your metadata.

Keep `sp.key` readable only by the app; it belongs in the host `.env` or a
mounted file, never in the repo. Rotating the pair means re-publishing metadata
to the IdP.

If either option is enabled **without** a key pair, MindRouter logs
`saml_sp_keypair_missing` and ignores it rather than letting python3-saml
refuse the whole configuration and take SAML login down.

**IdP-side setup:**

1. Register MindRouter as an SP using the metadata served at
   `https://<your-mindrouter-host>/saml/metadata`.
2. Enable assertion signing. For **assertion encryption**, either configure the
   SP key pair above (then the metadata carries the key the IdP needs), or
   disable encryption for this SP.
3. Release attributes: `mail`, `displayName`, `eduPersonPrincipalName` (or
   whatever you map via `SAML_ATTR_*` below). An email-format NameID also works
   as a fallback for the email (common with ADFS).

   **What counts is the `Name` of each attribute in the assertion, not its
   `FriendlyName`.** Shibboleth sends long names by default, and sign-in then ends
   with "SAML assertion is missing a usable email attribute". Either let the
   identity provider send the short names, or set the long ones in `.env`:

   ```bash
   SAML_ATTR_EMAIL=urn:oid:0.9.2342.19200300.100.1.3
   SAML_ATTR_NAME=urn:oid:2.16.840.1.113730.3.1.241
   SAML_ATTR_USERNAME=urn:oid:1.3.6.1.4.1.5923.1.1.1.6
   ```

**MindRouter-side env vars — metadata-URL style (typical Shibboleth):**

```bash
SAML_SP_ENTITY_ID=https://<your-mindrouter-host>/saml/metadata
SAML_IDP_METADATA_URL=https://idp.example.edu/idp/shibboleth
```

**— or explicit style (no metadata URL available):**

```bash
SAML_SP_ENTITY_ID=https://<your-mindrouter-host>/saml/metadata
SAML_IDP_ENTITY_ID=https://idp.example.edu/idp/shibboleth
SAML_IDP_SSO_URL=https://idp.example.edu/idp/profile/SAML2/Redirect/SSO
SAML_IDP_X509_CERT="MIIC...single-line base64, no PEM headers..."
```

**Optional:**

```bash
# Defaults to <APP_BASE_URL>/login/saml/acs when unset:
SAML_SP_ACS_URL=https://<your-mindrouter-host>/login/saml/acs
SAML_DISPLAY_NAME=Example University
SAML_DEFAULT_GROUP=other
# Attribute mapping (defaults are eduPerson conventions):
SAML_ATTR_EMAIL=mail
SAML_ATTR_NAME=displayName
SAML_ATTR_USERNAME=eduPersonPrincipalName
```

Subject selection for account keying: persistent NameID if the IdP sends one,
else the `SAML_ATTR_USERNAME` attribute (ePPN), else the email.

**Configure your IdP to release a persistent (or otherwise stable) NameID.**
MindRouter asks for
`urn:oasis:names:tc:SAML:2.0:nameid-format:persistent` in its AuthnRequest but
does **not** verify the format it gets back, so an IdP configured for
**transient** NameIDs will hand MindRouter a new subject on every login. The
consequence is a one-login lockout: the first login provisions the account and
stamps `sso_provider`; the second login misses on subject, falls through to the
email match, sees `sso_provider` already set, and is **refused** permanently
(`sso_email_link_refused`). Clearing the stale identity requires editing the
`users` row directly in the database — there is no admin UI or API for it. If
your IdP cannot emit a persistent NameID, release a stable
`eduPersonPrincipalName` and suppress the NameID.

**SAML requires HTTPS.** The `saml_request_id` cookie that carries the
AuthnRequest ID is set `SameSite=None; Secure`, because the IdP returns the
assertion by a **cross-site HTTP-POST** to the ACS and browsers withhold
`SameSite=Lax` cookies on cross-site POSTs. A `Secure` cookie is not stored
over plain `http`, so SAML cannot be exercised against a plain-http dev URL —
the ACS will reject every response as unsolicited. Test SAML against a TLS
origin.

**Dependency note:** python3-saml and its xmlsec system libraries **ship in the
Docker image** (`Dockerfile` installs `libxmlsec1-dev` + `libxmlsec1-openssl`
and runs `pip install -e .[saml]`). Bare-metal installs need
`apt install libxmlsec1-dev libxmlsec1-openssl` then `pip install .[saml]`.
Without it, SAML routes fail gracefully with a "SAML support is not installed"
error; the other providers are unaffected (the import is lazy). `GET
/saml/metadata` returns **404** (`SAML is not configured`) when the SAML env
vars above are unset, and **501** (`SAML support is not installed`) when
python3-saml is absent — but do **not** rely on the status code to tell the two
apart. `metadata_response()` builds the SAML settings first, and in the common
metadata-URL setup that build needs the python3-saml metadata parser: with
`SAML_IDP_METADATA_URL` set and the library missing, settings construction
fails and you get **404**, not 501. The 501 is only reliably reached in the
explicit entity-id / SSO-URL / cert configuration. Confirm the library
directly (`python -c "import onelogin.saml2"`) rather than inferring it from
the response code.

---

## JIT provisioning and account linking

All providers share the same semantics (`find_or_create_sso_user()` in
`sso/base.py`; the Azure driver implements the same logic with `azure_oid`):

1. **Lookup by `(provider, subject)` first** — the stable IdP identifier
   (OIDC `sub`, SAML persistent NameID, Azure object ID) stored on the user row.
2. **Then lookup by email** (lowercased), but **only unclaimed accounts are
   adopted**. If the matched account already carries **any** IdP identity —
   `azure_oid` set, or `sso_provider` set to *anything*, including the same
   provider — the login is **refused** and an `sso_email_link_refused` warning
   is logged. Email is an IdP-supplied attribute, not proof of ownership —
   without this rule, any enabled IdP could assert an existing user's address
   (including an admin's) and inherit that account.

   Because the refusal keys on `sso_provider` being set at all — not on it
   being a *different* provider — **an IdP that rotates its subject locks the
   user out after one login**: the second login misses on `(provider, subject)`,
   matches by email, sees `sso_provider` already set, and is refused. So the
   IdP must emit a **stable** subject: a persistent NameID for SAML (MindRouter
   requests `nameid-format:persistent` but does not verify what comes back), a
   stable `sub` for OIDC.

   Unclaimed accounts — notably **local username/password accounts** — are
   linked: the SSO identity is attached and **the local password is kept**, so
   the user can continue to log in either way. Display name is refreshed from
   the IdP on every login; **department and college are refreshed for Azure
   only** — `profile_from_claims()` (OIDC/Google) and `profile_from_assertion()`
   (SAML) never populate those fields, so they stay empty for those providers.

   Moving a user between providers, or clearing a stale identity after a
   subject rotation, means editing `azure_oid` / `sso_provider` / `sso_subject`
   on the `users` row **directly in the database**. There is no admin UI or API
   for it.
3. **Otherwise, a new user is created:**
   - Username = local part of the username hint (ePPN /
     `preferred_username`) or email; on collision, `_<first 8 chars of subject>`
     is appended.
   - No password hash. The account is SSO-only: it has no local password and
     cannot use the local login form. There is currently **no admin UI or API
     to add one** — `/dashboard/change-password` returns early when
     `password_hash` is NULL, and the admin user-update endpoint has no password
     field. A local credential means creating a separate local account (admin →
     **Users** → *Create Local User*) or setting the hash directly in the
     database.
   - Group = the provider's `*_DEFAULT_GROUP` setting (default `other`).
     **The group must already exist** — create it on the admin **Groups** page
     first. If the named group does not exist, provisioning is refused: the
     user is bounced to the login page with "Failed to provision user
     account" and the server logs `sso_default_group_missing` naming the
     group. Existing users are unaffected; fix the setting (or create the
     group) and the login succeeds on retry.
   - **Limits come from the group** (token budget, RPM and scheduler weight are
     read from it on each request, so nothing is copied to the account).

> **SSO cannot create your first admin.** Every SSO account is provisioned into
> a non-admin group chosen at provision time — `*_DEFAULT_GROUP` (default
> `other`), or for Azure the
> [Entra rules](#entra-groups-and-mindrouter-groups) or the `jobTitle` mapping
> falling back to `AZURE_AD_DEFAULT_GROUP` — nothing promotes a first user, and creating the
> API key needed to drive the admin API requires a principal that does not
> exist yet. Bootstrap the local `admin` account first
> ([DEPLOYMENT.md → Bootstrap the First Admin Account](../deploy/DEPLOYMENT.md)),
> **then** either pre-create a local account whose email matches your SSO email
> and put it in the `admin` group (your first SSO login links to it and keeps
> the group — do this *before* logging in via SSO), or log in via SSO once and
> promote that account from Admin → Users. The installer creates `admin`, and
> gives it your email address if you enter one, so that your first SSO login
> gets it.
>
> Do **not** point a `*_DEFAULT_GROUP` at `admin` as a shortcut: it makes every
> user from that provider an admin for as long as it is set, and the group is
> fixed at provision time, so accounts created in the meantime stay admin after
> you change it back. Keep the local `admin` account as your way back in — an
> SSO-provisioned account can never be given a local password.

Deactivated accounts (`is_active = false`) are refused at login regardless of
provider.

## Login button labels (branding tie-in)

Button labels come from `enabled_providers()` in `sso/registry.py` and tie into
**Admin → Branding → "Institution / organization name"** (`branding.org_name`):

- **Azure AD** is treated as the primary/institutional provider: its button is
  labeled with the branding org name (e.g. "Sign in with Example University");
  falls back to "SSO" when no org name is set.
- **SAML** uses the org name when Azure is not enabled and `SAML_DISPLAY_NAME`
  is left at its default `SSO`; otherwise it shows `SAML_DISPLAY_NAME`.
- **Generic OIDC** uses the org name when it is the first enabled provider and
  `OIDC_SSO_DISPLAY_NAME` is left at its default `SSO`; otherwise it shows
  `OIDC_SSO_DISPLAY_NAME`.
- **Google** is always labeled "Google".

Practical rule: for your institutional IdP, set the org name in Admin →
Branding and leave `*_DISPLAY_NAME` alone; for secondary providers, set an
explicit `OIDC_SSO_DISPLAY_NAME` / `SAML_DISPLAY_NAME`.

## Environment variable reference

| Variable | Default | Required? |
|---|---|---|
| `AZURE_AD_CLIENT_ID` | – | Required for Azure |
| `AZURE_AD_CLIENT_SECRET` | – | Required for Azure |
| `AZURE_AD_TENANT_ID` | – | Required for Azure |
| `AZURE_AD_REDIRECT_URI` | `https://your-domain.example.com/login/azure/authorized` (placeholder) | Required for Azure (absolute URL) |
| `AZURE_AD_DEFAULT_GROUP` | `other` | Optional |
| `GOOGLE_SSO_CLIENT_ID` | – | Required for Google |
| `GOOGLE_SSO_CLIENT_SECRET` | – | Required for Google |
| `GOOGLE_SSO_REDIRECT_URI` | `<APP_BASE_URL>/login/google/authorized` | Optional |
| `GOOGLE_SSO_HOSTED_DOMAIN` | – | Optional (restricts to a Workspace domain) |
| `GOOGLE_SSO_DEFAULT_GROUP` | `other` | Optional |
| `OIDC_SSO_ISSUER` | – | Required for OIDC |
| `OIDC_SSO_CLIENT_ID` | – | Required for OIDC |
| `OIDC_SSO_CLIENT_SECRET` | – | Required for OIDC |
| `OIDC_SSO_REDIRECT_URI` | `<APP_BASE_URL>/login/oidc/authorized` | Optional |
| `OIDC_SSO_DISPLAY_NAME` | `SSO` | Optional |
| `OIDC_SSO_SCOPES` | `openid profile email` | Optional |
| `OIDC_SSO_DEFAULT_GROUP` | `other` | Optional |
| `SAML_SP_ENTITY_ID` | – | Required for SAML |
| `SAML_SP_ACS_URL` | `<APP_BASE_URL>/login/saml/acs` | Optional |
| `SAML_IDP_METADATA_URL` | – | Required for SAML unless the explicit trio below is set |
| `SAML_IDP_ENTITY_ID` | – | Required if no metadata URL |
| `SAML_IDP_SSO_URL` | – | Required if no metadata URL |
| `SAML_IDP_X509_CERT` | – | Required if no metadata URL |
| `SAML_DISPLAY_NAME` | `SSO` | Optional |
| `SAML_DEFAULT_GROUP` | `other` | Optional |
| `SAML_ATTR_EMAIL` | `mail` | Optional |
| `SAML_ATTR_NAME` | `displayName` | Optional |
| `SAML_ATTR_USERNAME` | `eduPersonPrincipalName` | Optional |

**Note on `AZURE_AD_REDIRECT_URI`:** in a Docker Compose deployment you must set
it explicitly. Compose passes it as `${AZURE_AD_REDIRECT_URI:-}`, so an unset
variable arrives in the container as an **empty string** — the placeholder
default in `settings.py` never applies, and the Azure flow will fail with a
redirect-URI mismatch.

## Switching a provider off

Empty the values that switch it on (see the table under [Overview](#overview)) in
`.env`, for example `AZURE_AD_CLIENT_ID=` and `AZURE_AD_TENANT_ID=`, and
[restart the app](#deployment-reminder). Its button disappears from the login page.

- The accounts of its people stay, and their API keys go on working. But only
  those who also have a local password can still sign in. Deactivate accounts that
  should not be used any more under **Admin → Users**.
- Whoever is signed in stays so for up to 7 days.

## Deployment reminder

The app reads settings from the **container** environment. How values get there
depends on which Compose stack the deployment runs, and the two stacks in this
repo do it differently — check which one you are on before editing anything:

| Stack | Put values in | How they reach the container |
|---|---|---|
| `docker-compose.yml` (host-networked stack; what a bare `docker compose` command starts unless `.env` sets `COMPOSE_FILE`) | `/opt/mindrouter/.env` on the host | Compose interpolates `${VAR:-}` into the service's `environment:` block. Every variable in the table above, including `AZURE_AD_DEFAULT_GROUP`, is **already wired through**, so setting it in the env file is enough. |
| `docker-compose.prod.yml` (nginx/TLS stack; see [../deploy/DEPLOYMENT.md](../deploy/DEPLOYMENT.md)) | `.env` in the deployment directory (installs from before 2.9.124 may also have `.env.prod`, which is still read; `.env` wins) | The service declares `env_file:`, so the file is handed to the container wholesale. Any variable you add is picked up as-is. |

- **No compose edit is needed for the variables in the table above** on either
  stack. If you add a variable that is *not* listed there and you run the
  `docker-compose.yml` stack, add a matching `- NEW_VAR=${NEW_VAR:-}` line to its
  `environment:` block; the `env_file:` stack needs no such edit.
- **Secrets stay on the host.** `.env` (and a legacy `.env.prod`) is never committed: no
  client secrets, no certificates, no private keys in the repo.
- **Restart with the same Compose file the deployment was started with.**
  Settings are cached per process (see Overview), so a recreate is required:

  ```bash
  # docker-compose.yml stack
  docker compose up -d

  # docker-compose.prod.yml stack: only the app, then nginx, which has to find it again
  docker compose -f docker-compose.prod.yml up -d --no-deps app
  docker compose -f docker-compose.prod.yml restart nginx
  ```

  On the production stack both databases read the same `.env`. A plain `up -d`
  therefore restarts them, too: now, if you use it here, or the next time you do.

  These are not interchangeable. The two files share a directory, so Compose
  gives them one project name and their services have the same names: on a host
  started with `-f docker-compose.prod.yml`, the bare command (without
  `COMPOSE_FILE=docker-compose.prod.yml` in `.env`) **replaces** the running
  containers with the other stack's definitions instead of reloading your SSO
  settings.
- **`APP_BASE_URL` must name this deployment's own public HTTPS origin** before
  any provider will work; redirect URIs and the SAML `Destination` check are
  derived from it. On the `docker-compose.yml` stack it is passed through as
  `${APP_BASE_URL:-}`, so leaving it unset delivers an **empty string** to the
  app, and every SSO login is then refused with an error banner
  (`sso_app_base_url_missing` in the log). On the `docker-compose.prod.yml`
  stack a key missing from `.env` means the placeholder
  `https://your-domain.example.com`, which fails at the IdP with a redirect URI
  mismatch. Set it explicitly. See the Security notes below.

---

## Security notes

Behavior enforced by the shared framework (see `sso/base.py`, `sso/oidc.py`,
`sso/saml.py`):

- **Email linking only adopts unclaimed accounts.** A login is refused (logged
  as `sso_email_link_refused`) when the email matches an account already bound
  to any identity provider. Prevents a second enabled IdP from asserting an
  existing user's address — including an admin's — and inheriting the account.
  Since 2.9.0 the Azure driver enforces this too.
- **Unverified emails are rejected** for OIDC/Google **when the IdP sends
  `email_verified` and it is not true**; IdPs that omit the claim entirely are
  trusted. The claim is normalized, so string forms (`"false"`, `"0"`) do not
  pass.
- **CSRF state** is a signed, timed token (10 min) round-tripped through an
  HttpOnly cookie, checked on every OIDC callback.
- **SAML is SP-initiated only.** The ACS requires a signed `saml_request_id`
  cookie from `/login/saml` and requires the response's `InResponseTo` to echo
  that AuthnRequest ID, so unsolicited IdP-initiated POSTs to the ACS are
  refused. (This is enforced in MindRouter, not by a library setting —
  python3-saml has no unsolicited-response option, and it skips its own
  `InResponseTo` comparison when the response omits the attribute.)
  `rejectDeprecatedAlgorithm` blocks SHA-1 signatures, and assertions must be
  signed (`strict` mode). That cookie is `SameSite=None; Secure` so it survives
  the IdP's cross-site POST to the ACS, which makes **HTTPS a hard requirement
  for SAML**. Note: IdP-initiated login (e.g. launching MindRouter from a
  campus app portal tile) is therefore not supported — users must start at the
  MindRouter login page.
- **SAML IdP metadata must be served over HTTPS** — it carries the signing
  certificate, the only trust anchor for assertion validation. A plain-`http`
  `SAML_IDP_METADATA_URL` disables the provider. For a stronger anchor, pin the
  certificate locally with `SAML_IDP_ENTITY_ID` / `SAML_IDP_SSO_URL` /
  `SAML_IDP_X509_CERT` instead of fetching metadata.
- **Public URLs are derived from `APP_BASE_URL` rather than from request
  headers — keep `APP_BASE_URL` set.** OIDC redirect URIs and the SAML
  Destination/Recipient check are built from the configured base URL, so a
  spoofed `Host` or `X-Forwarded-Host` cannot influence them. If `APP_BASE_URL`
  is blank, both paths fail closed (`public_base_url()` in `sso/base.py`): the
  login is refused rather than built from client-controlled headers. Point it
  at your public HTTPS origin.
- **What the IdP must sign (SAML):** the **assertion**
  (`wantAssertionsSigned: true`). A message-level signature on the SAML
  `<Response>` is **not** required (`wantMessagesSigned: false`).
- **Encrypted assertions (SAML) require an SP key pair.** Configure
  `SAML_SP_X509_CERT` / `SAML_SP_PRIVATE_KEY` (see "SAML SP key pair" above)
  and set `SAML_WANT_ASSERTIONS_ENCRYPTED=true`; otherwise encryption must be
  disabled for this SP at the IdP. Stock Shibboleth encrypts by default, and a
  mismatch fails **at the IdP** before any response reaches MindRouter — so
  nothing appears in MindRouter's logs. The private key is a secret: host
  `.env` or a mounted file, never the repo.
- **`SECRET_KEY` underpins the SSO handshake.** The signed OIDC `state` cookie
  and the SAML `saml_request_id` cookie are both signed with it
  (`state_serializer()` in `sso/base.py`). A weak or leaked `SECRET_KEY`
  therefore weakens OIDC CSRF protection and SAML SP-initiated-only
  enforcement; rotating it invalidates any login already in flight.
