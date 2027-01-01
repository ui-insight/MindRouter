# The MindRouter installer

`install.sh` installs MindRouter's production stack (`docker-compose.prod.yml`) on one gateway host, sets up sign-in with your organization's accounts, and upgrades the install later. For a new install it asks for everything it needs, shows a summary, and changes nothing until you say yes.

```bash
git clone https://github.com/ui-insight/MindRouter.git
cd MindRouter
./install.sh
```

Later you start the same command again. What it does depends on what it finds:

| On this host | `./install.sh` |
|---|---|
| Nothing is installed | [asks its questions](#the-questions), then installs |
| An install it made or took over | shows [a menu](#the-menu-of-a-running-install): upgrade, sign-in and groups, other settings, status |
| A run that stopped before it finished | carries on from there, with the same passwords and the same backup |
| An install made by hand | offers to [take it over](#taking-over-an-install-made-by-hand) |

To run it from a script, see [Without questions](#without-questions). To do each step yourself, follow [deploy/DEPLOYMENT.md](../deploy/DEPLOYMENT.md).

## Before you start

- **A Linux host:** Rocky Linux 8 or 10, or Ubuntu 24.04. Full installs and upgrades have been run on Rocky Linux 10.3 and Ubuntu 24.04. Other distributions work if they run Docker.
- **Docker Engine with the Compose plugin 2.24 or later**, from Docker's own repository ([DEPLOYMENT.md, Step 1](../deploy/DEPLOYMENT.md#step-1-install-dependencies-if-needed)), and **git, openssl and curl**. Run the installer as a user in the `docker` group, or as a user who can `sudo`.
- **Ports 80 and 443 free.** Docker publishes them around firewalld and ufw, so the host firewall neither has to be opened for MindRouter nor keeps anyone out: restrict access in the network's firewall if you need to.
- **A DNS name for the host**, and ideally a certificate for it. Both can come later.
- **Values for sign-in with your organization's accounts** ([which ones](#sign-in-and-groups)), or a colleague who can get them. They can come later, too.
- **About 10 GB free for Docker images**, plus room for the databases, which grow with use.
- **Outbound access while building**, to Docker Hub, the Ubuntu archive and PyPI. Users' browsers load scripts and styles from cdn.jsdelivr.net.
- **SELinux:** if it is enforcing *and* Docker labels containers (Docker CE on Rocky Linux 8 does not by default), the installer prints the `chcon` command to run.

## The questions

The installer first checks the host, so no answer is lost to a host that is not ready. Then it asks. For a quick test, press Enter at every question.

| | Question | Enter means | Notes |
|---|---|---|---|
| 1 | Public hostname | this host's DNS name; without one, its IPv4 address | The name people type in their browser. `localhost` and `example.*` names are refused. |
| 2 | Certificate file, and its private key | a self-signed one, for testing | A PEM file with the full chain. The key must belong to it and have no passphrase. You get a warning if the certificate does not name the host or ends within 30 days. A pair that is in `nginx/ssl/` already is offered instead. |
| 3 | Data directory | `/srv/mindrouter` | For databases, uploaded files, logs and backups. Keep it outside the checkout. |
| 4 | Password of `admin`, the first administrator | one is made, and shown at the end | At least 12 characters. |
| 5 | Include LibreOffice? | yes | See below. |
| 6 | Which sign-in provider? | none for now | Microsoft Entra, Google, OpenID Connect or SAML. See [Sign-in and groups](#sign-in-and-groups). |
| 7 | Your email address | nobody | Asked only after some providers. Whoever signs in with this address gets the account `admin`. |
| 8 | Who decides about groups? | MindRouter | Asked only after Microsoft Entra. |

A wrong entry is explained and asked again. Then comes the summary:

```
Please check. Nothing has been changed yet.
  1  Address         https://mindrouter.your-site.edu
  2  Certificate     /home/you/mindrouter.crt
  3  Data            /srv/mindrouter
  4  Administrator   admin, with your password
  5  LibreOffice     yes
  6  Sign-in         Microsoft Entra, and "admin" with the password
  7  Your email      you@your-site.edu gets the account "admin"
  8  Groups          Entra rules, with exceptions
       rule 1        Entra group 9f1c2d3e-0000-1111-2222-333344445555: Faculty

The installation takes a while and asks nothing more.
Install now? (yes, no, or a number to change that line) [yes]:
```

If you stop before this yes, nothing was changed and your answers are not kept. The same holds until the line `Writing .env... done`, for example if `sudo` refuses to create the data directories. If the installation stops after that line, start `./install.sh` again: it carries on, and asks at most for the password of `admin`, which is not stored anywhere.

**LibreOffice** lets the OCR endpoints (`/v1/ocr`, `/v1/ocrmd`) read Office documents. Without it the image is much smaller, and Office uploads are refused with a `415` asking for a PDF; images, PDFs and chat attachments work either way ([README: Building without LibreOffice](../README.md#building-without-libreoffice)).

All other settings take the value in `.env.prod.example`. Change them afterwards in `.env`, then run `docker compose up -d`.

## Sign-in and groups

People can sign in with the account they already have at your organization, once MindRouter is registered at its provider. The installer shows the steps for that. Have these values at hand:

| Provider | Values | Address to register |
|---|---|---|
| Microsoft Entra | Directory (tenant) ID, application (client) ID, client secret (its "Value") | `https://<host>/login/azure/authorized` |
| Google Workspace | Client ID, client secret, your domain | `https://<host>/login/google/authorized` |
| OpenID Connect | Issuer address, client ID, client secret | `https://<host>/login/oidc/authorized` |
| SAML 2.0 | Metadata address of your identity provider | `https://<host>/login/saml/acs`, entity ID `https://<host>/saml/metadata` |

- **The values are tried before anything is written.** Microsoft is asked about the three Entra values, and only a wrong one is asked again. For OpenID Connect and SAML the provider's public page is read. Whether a secret of Google or OpenID Connect is right shows only at the first sign-in.
- **Something is missing?** Press Enter at that value. The installation goes on without the provider, and repeats the address to register at the end. Later start `./install.sh` again and choose 2.
- **Google:** enter your Workspace domain. With the word `anyone` instead, everybody who has a Google account can sign in and gets an account. Google needs a DNS name; it does not accept an IP address.
- **Your email address** is asked during a first install, after Entra, SAML, and Google with a domain. For Entra, enter the one that your profile there shows as "Email"; it can differ from the name you type to sign in. Check it in the summary: with a colleague's address, the colleague would become administrator. In all other cases sign in once, then sign in as `admin` and give yourself the group Admin under **Admin → Users**.
- **`admin` can always sign in** with the password, under "Sign in with a local account".

**Groups.** Each person is in one MindRouter group, which sets how much they may use. After Entra the installer asks who decides which group that is:

1. **MindRouter** (the default). New people are put into Students, Faculty or Staff by their job title, all others into Other. Later an administrator can move them.
2. **Entra rules, with exceptions.** You say which Entra group belongs to which MindRouter group. That is looked up at each sign-in. A group that an administrator chose for a person stays.
3. **Entra rules only.** The same, without exceptions.

A rule needs the *Object ID* of an Entra group. If a person fits several rules, the first one counts, so begin with the group that may use the most. Use only Entra groups that people cannot join by themselves. You can change the rules at any time under **Admin → Groups → Change**: see [Entra groups and MindRouter groups](sso-configuration.md#entra-groups-and-mindrouter-groups). People who sign in with another provider start in the group Other.

## The menu of a running install

```
MindRouter 2.9.154 is installed here: https://mindrouter.your-site.edu
Looking for a newer release... 2.9.160

  1  Upgrade to 2.9.160 (both databases are backed up first; MindRouter is away
     for a few minutes)
  2  Sign-in and groups (now: local accounts only)
  3  Hostname, certificate or LibreOffice
  4  Show what is installed
Your choice (1-4) [1]:
```

Without a newer release, 1 is "Check that everything works". The menu appears only at a terminal and without options. These options go straight to 2, 3 and 4:

```bash
./install.sh --sso
./install.sh --reconfigure
./install.sh --status
```

**2 and 3 change everything or nothing.** If a step fails, if you press Ctrl+C, or if HTTPS no longer answers, the previous settings are put back (by the next run, if this one was killed). One exception: rules for groups are saved last. If only that fails, sign-in stays on, the status is 5, and you enter the rules on the page **Admin → Groups → Change**. Only the app and nginx restart: running requests get a minute to finish, and people stay signed in. (The databases read the same `.env`, so the next `docker compose up -d` restarts them as well.)

### Sign-in and groups (2)

Set up one provider in each run, or change its values; Enter keeps what is there. MindRouter must be running, in the version of this checkout.

- **A new client secret for Entra** (they expire): make it in Entra, choose 2, then 1, press Enter at the two IDs and enter the new "Value".
- **A second provider:** whoever signs in with one provider today cannot use another one with the same email address.
- **Rules for groups:** if people sign in with Entra already, or if there are rules, this is changed on the page **Admin → Groups → Change**. There you can try rules first, without moving anybody.
- **Switching a provider off:** see [sso-configuration.md](sso-configuration.md#switching-a-provider-off).

### Hostname, certificate or LibreOffice (3)

- **A new hostname** also changes the addresses for sign-in, and makes a new certificate if the old one was self-signed. The end names the address to register at each provider; until then nobody can sign in through it. The SAML entity ID stays: it is the name by which your identity provider knows MindRouter.
- **A renewed certificate:** enter both files. Only nginx restarts for this, and it cuts off answers that still need more than about 10 seconds, so renew at a quiet time. A renewal tool can run this as the user who installed MindRouter, who must be able to read them:

  ```bash
  MR_INSTALL_TLS_CERT=/path/to/fullchain.pem MR_INSTALL_TLS_KEY=/path/to/privkey.pem \
    ./install.sh --reconfigure --non-interactive
  ```

- **LibreOffice:** the image is rebuilt first, while MindRouter keeps running.

For anything else, edit `.env` and run `docker compose up -d`.

## Upgrading

Choose 1 in the menu, or:

```bash
./install.sh --non-interactive   # to the newest release tag (vX.Y.Z) newer than this one
./install.sh --ref v2.9.130      # to a chosen release, branch or commit
```

An upgrade:

1. Fetches the release tags. It refuses to go to an older version, or to overwrite local changes to tracked files.
2. Saves `.env`, the state and the current commit in `<data>/backups/<time>-upgrade-from-<version>/`, and tags the running image `<project>-app:<version>-rollback`.
3. Checks out the release and hands over to its installer, which adds settings the release introduced. Your values are never changed.
4. Builds the new image and checks the configuration while the old app keeps serving.
5. Dumps both databases into the backup directory, and stops if a dump is incomplete. `--skip-backup` skips this, for when you take your own backups.
6. If the release changes the MariaDB version, stops the app, gives both databases up to 5 minutes to shut down cleanly, and starts them on the new version ([DEPLOYMENT.md, Upgrading MariaDB](../deploy/DEPLOYMENT.md#upgrading-mariadb)). Set `MARIADB_IMAGE_TAG` in `.env` to stay on a version for now.
7. Migrates, starts the new release, and checks it as after an install.

It ends with the commands to go back. **Going back restores the previous image and settings only:**

- Settings you changed after the upgrade, such as sign-in, are not in its backup. Note them first.
- Releases do not yet say whether their migrations work with the previous code. If the old version fails against the migrated database, restore the dump from step 5 ([DEPLOYMENT.md, Backup and Restore](../deploy/DEPLOYMENT.md#backup-and-restore)).
- Going back to a version before 2.9.139 needs a step before those commands ([DEPLOYMENT.md, Upgrading an install from before 2.9.139](../deploy/DEPLOYMENT.md#upgrading-an-install-from-before-29139)). The installer names the section to follow.

## Taking over an install made by hand

On a host installed from DEPLOYMENT.md (a `.env` or `.env.prod`, containers or a database volume from this checkout), the installer offers to take over instead of installing. It:

- **Refuses** if the containers were started from any compose file other than `docker-compose.prod.yml`. `docker-compose.yml` is a different stack.
- **Stops** if a host Apache serves ports 80 and 443 instead of the stack's nginx ([DEPLOYMENT.md, Alternative: External Apache Reverse Proxy](../deploy/DEPLOYMENT.md#alternative-external-apache-reverse-proxy)). That variant stays a manual install.
- **Keeps every value.** Settings from `.env.prod` move into `.env` (`.env` wins, as in the stack), and keys the example does not have are kept at the end. Both old files are saved in `.install-backups/<time>-adopt/`.
- **Keeps the data where it is.** It reads where each data directory is mounted today and writes that into `.env`. If a setting would point a database somewhere else, it stops and changes nothing.
- **Copies videos and meshes** out of the app container, where installs from before 2.9.124 kept them.
- **Pins the Compose project name** in `.env`, so the containers, volumes and image keep their names.
- Then backs up both databases and upgrades in place to the checked-out code, as in an upgrade. It says beforehand if MariaDB will move to a new version.

It asks before changing anything; `--yes` answers for it. Sign-in stays as it is; change it afterwards from the menu.

## Without questions

For automation, give the answers up front:

```bash
./install.sh --non-interactive --answers answers.env
```

`answers.env` holds `KEY=value` lines:

```bash
MR_INSTALL_HOSTNAME=mindrouter.your-site.edu
# Blank or missing: a self-signed certificate
MR_INSTALL_TLS_CERT=/etc/pki/tls/certs/mindrouter.crt
MR_INSTALL_TLS_KEY=/etc/pki/tls/private/mindrouter.key
MR_INSTALL_DATA_DIR=/srv/mindrouter
# Blank or missing: a password is generated and shown once
MR_INSTALL_ADMIN_PASSWORD=
# First install only: whoever signs in with this address gets the account admin
MR_INSTALL_ADMIN_EMAIL=you@your-site.edu
MR_INSTALL_LIBREOFFICE=yes
# Take over a manual install (same as --yes)
MR_INSTALL_ADOPT=yes
```

To set up sign-in and groups as well, add for example:

```bash
MR_INSTALL_SSO=entra
MR_INSTALL_ENTRA_TENANT_ID=11111111-2222-3333-4444-555555555555
MR_INSTALL_ENTRA_CLIENT_ID=aaaaaaaa-2222-3333-4444-555555555555
MR_INSTALL_ENTRA_CLIENT_SECRET='the-value-of-the-client-secret'
MR_INSTALL_GROUPS=both
MR_INSTALL_GROUP_RULES=9f1c2d3e-0000-1111-2222-333344445555=faculty 9f1c2d3e-0000-1111-2222-333344446666=staff
```

The file is read as text and never run, so `$(...)` is not expanded. A `#` after a space starts a comment; put a value that contains ` #` in quotes. The file must be an ordinary file, not a pipe; keep it private (`chmod 600`) if it holds a secret. The same names work as environment variables, which win over the file.

> **If you installed version 2.9.128 to 2.9.151 with a copy of this sample,** [set a new password for `admin`](#secrets). [DEPLOYMENT.md](../deploy/DEPLOYMENT.md#upgrading-an-install-from-before-29152) says why.

### All names

| Name | Value | If it is missing |
|---|---|---|
| `MR_INSTALL_HOSTNAME` | Public hostname or IPv4 address | This host's DNS name; without one, status 2 |
| `MR_INSTALL_TLS_CERT`, `MR_INSTALL_TLS_KEY` | Certificate with the full chain, and its private key | The pair in `nginx/ssl/`, else self-signed |
| `MR_INSTALL_DATA_DIR` | Data directory | `/srv/mindrouter` |
| `MR_INSTALL_ADMIN_PASSWORD` | Password of `admin`, at least 12 characters | One is generated |
| `MR_INSTALL_ADMIN_EMAIL` | Email of `admin`, only for a first install. Whoever signs in with it gets that account | `admin@mindrouter.local` |
| `MR_INSTALL_LIBREOFFICE` | `yes` or `no` | `yes` |
| `MR_INSTALL_ADOPT` | `yes`: take over an install made by hand | It is not taken over (status 4) |
| `MR_INSTALL_SSO` | `none`, `entra`, `google`, `oidc` or `saml` | No sign-in provider |
| `MR_INSTALL_ENTRA_TENANT_ID`, `MR_INSTALL_ENTRA_CLIENT_ID`, `MR_INSTALL_ENTRA_CLIENT_SECRET` | The three values from Entra | Needed for `entra` |
| `MR_INSTALL_GOOGLE_CLIENT_ID`, `MR_INSTALL_GOOGLE_CLIENT_SECRET`, `MR_INSTALL_GOOGLE_DOMAIN` | The domain is your Workspace domain, or `anyone` | Needed for `google` |
| `MR_INSTALL_OIDC_ISSUER`, `MR_INSTALL_OIDC_CLIENT_ID`, `MR_INSTALL_OIDC_CLIENT_SECRET` | The issuer starts with `https://` | Needed for `oidc` |
| `MR_INSTALL_SAML_METADATA_URL` | Metadata address of your identity provider | Needed for `saml` |
| `MR_INSTALL_GROUPS` | Who decides: `mindrouter`, `both` (Entra rules, with exceptions) or `entra` (Entra rules only). Only with Entra | `mindrouter` |
| `MR_INSTALL_GROUP_RULES` | `OBJECT-ID=group OBJECT-ID=group`; the first that fits counts | Needed for `both` and `entra` |

- **Everything is checked before anything is written.** An answer that is missing, wrong or refused by the provider ends the run with status 2 and is named. A provider that does not answer is only a warning.
- **On a running install** use `--sso --non-interactive` or `--reconfigure --non-interactive`. What you do not give stays as it is, so a new client secret needs only `MR_INSTALL_SSO=entra` and `MR_INSTALL_ENTRA_CLIENT_SECRET`, and a change of groups only the two names for groups. `MR_INSTALL_SSO=none` changes nothing; it does not switch sign-in off.
- **Rules for groups** from the answers apply at once, without a trial. Rules that are there already are never replaced: use the page or the [admin API](sso-configuration.md#entra-groups-and-mindrouter-groups) for that. If the answers name other rules, nothing about groups is changed, not even who decides, and the status is 5.
- **`--sso` without an install** makes a full install and needs `MR_INSTALL_SSO`. It also carries on with an unfinished one. With an unfinished upgrade, or an install made by hand, it stops with status 4: run `./install.sh` first.
- **Upgrades and takeovers** leave sign-in and groups alone, and say so if the answers name them.
- **In scripts always use `--non-interactive`**, also where there is a terminal. Without it the installer asks there for every answer that was not given, and without a terminal it stops with status 2.

### The result for scripts

`--json` prints one JSON object on standard output when it finishes (progress goes to standard error):

```json
{"status": "ok", "mode": "install", "version": "2.9.154", "url": "https://mindrouter.your-site.edu",
 "certificate": "provided", "libreoffice": true, "data_dir": "/srv/mindrouter",
 "sso": ["entra"], "groups": "both",
 "admin_api_key_file": "/opt/MindRouter/.admin_api_key", "admin_username": "admin",
 "admin_password": "only when generated"}
```

`status` is `verify_failed` when the exit status is 5. `mode` is `install`, `adopt`, `upgrade`, `reconfigure`, `sso`, or `status` when there was nothing to upgrade. `sso` lists the providers that are on and is missing when there is none; `groups` is there only with Entra. On an error, standard output is empty. `--status --json` prints the installed and the running version and the health of each service.

| Exit status | Meaning |
|---|---|
| 0 | Done, or nothing to change |
| 1 | A step failed (the message and `.install.log` say which). An install or upgrade: run it again to carry on. A change of settings: the previous ones are back |
| 2 | A bad option, or an answer that is missing or wrong |
| 3 | The host is not ready (Docker, Compose, ports, disk) |
| 4 | Refused or not confirmed: a downgrade, local changes, data that would move, a "no" to the last question, another run at work, `--sso` while MindRouter does not run |
| 5 | Installed or changed, but a check at the end failed, such as a sign-in page that does not lead to the provider, or rules for groups that could not be saved |
| 130 | Stopped with Ctrl+C, by a closed terminal or by the end of the input |

## What it does

1. Checks the host: Docker and Compose, ports, disk, memory, the firewall, SELinux, outbound access and local changes in the checkout.
2. Asks the questions, tries the sign-in values, and shows the summary.
3. Installs the certificate, or makes a self-signed one, and writes `.env` from `.env.prod.example`, with new passwords for the databases and Redis and a new `SECRET_KEY`.
4. Builds the app image, and checks the configuration with it before anything starts.
5. Starts both databases and Redis, creates the schema and the first administrator, and saves the rules for groups.
6. Starts the rest, and waits until the app is healthy.
7. Checks the result: HTTPS answers, the admin API key works, the app runs this version, both databases are connected, and the sign-in page leads to the provider. Microsoft and Google are also asked whether they know MindRouter's address.

At the end you see the login, where everything is, and a numbered list of what is left to do, such as [adding your first model server](../deploy/DEPLOYMENT.md#step-9-deploy-gpu-sidecar-agents).

## Files it writes

| Path | Mode | What |
|---|---|---|
| `.env` | 600 | All settings, including the database passwords and sign-in secrets. Back it up: the databases cannot be opened without it. |
| `.admin_api_key` | 600 | The first admin's API key. |
| `.install-state` | 644 | What was installed and when, and what an unfinished run needs to carry on. No secrets. |
| `.install-pid` | 644 | The process number of the last run, so that two cannot work at the same time. |
| `.install.log` | 600 | Every step's commands and output. No passwords or keys. |
| `nginx/ssl/fullchain.crt`, `server.key` | 644, 600 | The certificate nginx serves. |
| `.install-backups/` | 700 | The `.env` and certificate from before each change or takeover. They contain secrets: delete old folders when you no longer need them. |
| `<data>/artifacts`, `chat_files`, `video`, `mesh`, `logs` | | The app's files. |
| `<data>/mariadb`, `archive-db` | | The two databases. |
| `<data>/backups/` | 700 | Database dumps and settings taken before each upgrade, owned by the user who ran the installer. |

Those in the checkout are in `.gitignore`.

## Secrets

- Passwords, keys and client secrets never appear on a command line, where other users could see them in the process list. They are not shown while you type, and no log has them.
- `.env`, `.admin_api_key` and `.install-backups/` are private to the user who installed. But whoever may use Docker on this host can read the settings of every container, so give that right only to administrators.
- The generated admin password is printed, never stored. If it is lost, have another admin reset it from the dashboard, or set a new one through the admin API with the key in `.admin_api_key`. On the gateway host, in the checkout (the first admin has the ID 1; add `-k` if the certificate is self-signed):

  ```bash
  read -rsp "New password, at least 12 characters, without \" and \\: " pw; echo
  curl --config <(printf 'header = "Authorization: Bearer %s"\n' "$(cat .admin_api_key)") \
    -H "Content-Type: application/json" -d @<(printf '{"new_password": "%s"}' "$pw") \
    https://mindrouter.your-site.edu/api/admin/users/1/reset-password
  ```

  If `.admin_api_key` is missing as well, because the first install broke off while it created the administrator, nobody can get in, and the databases are still empty. Start afresh: `docker compose down`, remove the data directory, `.env` and `.install-state`, and run `./install.sh` again.

## When something fails

The message names the step, and `.install.log` has its full output. Fix the cause and run `./install.sh` again. Common causes:

- **`cannot run docker`**: start Docker (`sudo systemctl enable --now docker`), or add yourself to the `docker` group and log in again.
- **`ports 80 or 443 are in use`**: another web server is running. The message names its service or program when the installer runs as root or can use `sudo` without a password. Stop it, or see [DEPLOYMENT.md, Alternative: External Apache Reverse Proxy](../deploy/DEPLOYMENT.md#alternative-external-apache-reverse-proxy).
- **`mariadb is not empty`**: the data directory holds a database from an earlier install. Enter another directory. An old database can be opened only with the passwords in the `.env` it was created with.
- **The build fails**: usually no outbound access to Docker Hub, the Ubuntu archive or PyPI.
- **A database does not become healthy**: `docker compose logs mariadb`.
- **`/login/... does not lead to ...`**: the button for your provider does not work; the local sign-in does. Often this host cannot reach the provider. `docker compose logs app | grep -E 'sso|oidc|saml'` says more. To correct a value, run `./install.sh --sso`.
- **`... does not seem to know this address yet`**: compare the address in the message with the one at the provider, and add it there if it is missing. Nothing has to be changed in MindRouter.
- **`another ./install.sh runs here at this moment`**: often an earlier run that goes on after its connection froze. Wait for it, or stop it with the command in the message; then start `./install.sh` again.
- **Nobody can sign in with Entra any more**: the client secret has probably expired. See [sso-configuration.md](sso-configuration.md#when-the-client-secret-expires).
- **`nginx is published on 127.0.0.1:443 only`**: only this host reaches MindRouter. Look for `com.docker.network.bridge.host_binding_ipv4` in `docker network inspect mindrouter_mindrouter_network` (or your project's network) or in a Compose override file. Docker's `"ip"` setting in `/etc/docker/daemon.json` is not the cause: it covers only Docker's default `bridge` network, and the stack has its own.
