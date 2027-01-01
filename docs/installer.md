# The MindRouter installer

`install.sh` installs MindRouter's production stack (`docker-compose.prod.yml`) on one gateway host, upgrades it to new releases, and can take over an install made by hand from [deploy/DEPLOYMENT.md](../deploy/DEPLOYMENT.md). It asks five questions, writes the settings, builds and starts the stack, creates the first admin, and checks the result. That guide stays the reference for what each step does; the installer runs those steps in the same order.

```bash
git clone https://github.com/ui-insight/MindRouter.git
cd MindRouter
./install.sh
```

## Before you start

- **A Linux host:** Rocky Linux 8 or 10, or Ubuntu 24.04. A full install and upgrades have been run on Rocky Linux 10.3. Other distributions work if they run Docker; the installer says so and carries on.
- **Docker Engine with the Compose plugin 2.24 or later**, from Docker's own repository ([DEPLOYMENT.md, Step 1](../deploy/DEPLOYMENT.md#step-1-install-dependencies-if-needed)). Run the installer as a user in the `docker` group, or as a user who can `sudo`.
- **git, openssl and curl.**
- **Ports 80 and 443 free.** Ports Docker publishes go around firewalld and ufw, so the host firewall does not have to be opened for MindRouter, and it does not keep anyone from it either: restrict access in the network's firewall if you need to. The installer reports what ufw, or the firewalld zone of the interface that carries the default route, lists, and changes neither.
- **A DNS name for the host**, and ideally a certificate for it. Without a certificate the installer makes a self-signed one, which is fine for testing.
- **About 10 GB free for Docker images**, plus room for the databases, which grow with use.
- **Outbound access while building**: the image build downloads from Docker Hub, the Ubuntu archive and PyPI. Users' browsers load the dashboard's scripts and styles from cdn.jsdelivr.net.
- **SELinux**: if it is enforcing *and* Docker labels containers (`selinux-enabled` in the Docker daemon), the installer warns and prints the `chcon` command for the data directory and the checkout. Docker CE on Rocky Linux 8 does not label containers by default.

## The questions

| Question | Default | Notes |
|---|---|---|
| Public hostname | this host's full name, or the DNS name of its address | A full DNS name (or an IPv4 address). `localhost` and `example.*` names are refused. It sets `APP_BASE_URL`, `CORS_ORIGINS` and the single sign-on redirect URI. |
| TLS certificate and key | blank: self-signed | A full-chain PEM certificate and its private key. The installer checks that the key belongs to the certificate, warns when the certificate does not name the host or expires within 30 days, and copies both to `nginx/ssl/`. |
| Data directory | `/srv/mindrouter` | Databases, uploaded files, videos, meshes, logs and backups, one directory each. Keep it outside the checkout. |
| Admin password | blank: generated | At least 12 characters. A generated password is printed once, as soon as the admin exists and again at the end. Store it then. |
| Include LibreOffice? | yes | See below. |

**LibreOffice** lets the OCR endpoints (`/v1/ocr`, `/v1/ocrmd`) read Office documents (DOCX, PPTX, XLSX, DOC, PPT, XLS) by laying them out into pages. Without it the image is much smaller, and Office uploads are refused with a `415` asking for a PDF; images, PDFs and chat attachments work either way. [README: Building without LibreOffice](../README.md#building-without-libreoffice) has the details. Change your mind later with `./install.sh --reconfigure`, which rebuilds the image.

Everything else takes the value in `.env.prod.example`. Change it afterwards in `.env` and run `docker compose up -d`.

## What it does

1. Checks the host: Docker and Compose first, before any question; then ports, disk, memory, DNS, the firewall, SELinux, outbound access and whether the checkout has local changes.
2. Writes `.env` from `.env.prod.example`, in the example's order with its comments. It generates the database passwords, the Redis password and `SECRET_KEY` (64 hex characters each, safe inside the database URLs), derives the URLs from the hostname, and points every data directory, including both databases, at the data directory.
3. Installs the certificate, or makes a self-signed one that names the host.
4. Builds the app image, then checks the configuration against it (`python -m backend.app.bootstrap check`) before anything starts.
5. Pulls the MariaDB, Redis and nginx images, prepares the data directories, starts both databases and Redis, and waits until they are healthy.
6. Migrates the schema in a one-off container and confirms it is current.
7. Creates the first admin (`admin`, email `admin@mindrouter.local` unless you set another). The password goes in on standard input and the API key comes back on standard output, into `.admin_api_key`.
8. Starts the rest of the stack and waits for the app.
9. Checks the result: HTTPS answers through nginx, the admin API key works (`GET /api/admin/nodes`), the app reports this release's version, the database is connected with a current schema, and the archive database connected.

Then it prints the URL, the admin login and where everything is. Next: register your inference backends ([DEPLOYMENT.md, Step 9](../deploy/DEPLOYMENT.md#step-9-deploy-gpu-sidecar-agents)), and set up single sign-on if you want it ([docs/sso-configuration.md](sso-configuration.md)). The redirect URIs it needs are derived from the hostname already.

## Files it writes

| Path | Mode | What |
|---|---|---|
| `.env` | 600 | All settings, including the database passwords. Back it up: the databases cannot be opened without it. |
| `.admin_api_key` | 600 | The first admin's API key. |
| `.install-state` | 644 | What was installed, when, and with which answers. No secrets. |
| `.install.log` | 600 | Every step's commands and output. No passwords or keys. |
| `nginx/ssl/fullchain.crt`, `server.key` | 644, 600 | The certificate nginx serves. |
| `.install-backups/` | 700 | The settings files an install had before the installer took it over, or a `.env` that no stack had used, saved before a fresh install replaced it. |
| `<data>/artifacts`, `chat_files`, `video`, `mesh`, `logs` | | The app's files. |
| `<data>/mariadb`, `archive-db` | | The two databases. |
| `<data>/backups/` | 700 | Database dumps and settings taken before each upgrade, owned by the user who ran the installer. |

All of them are in `.gitignore`.

## Running it again

The installer works out what to do from what it finds:

- **Nothing installed**: a fresh install.
- **An install it made**: an upgrade, if a newer release exists; otherwise it checks the install and stops.
- **A run that stopped before it finished** (a failed build, a network error, Ctrl-C): it carries on from where it stopped, with the same passwords and the same backup.
- **An install made by hand**: it offers to take it over (below).

## Upgrading

```bash
./install.sh                  # to the newest release tag (vX.Y.Z) newer than this one
./install.sh --ref v2.9.130   # to a chosen release, branch or commit
```

An upgrade:

1. Fetches the release tags, and refuses to go to an older version or to overwrite local changes to tracked files.
2. Saves `.env`, the state and the current commit in `<data>/backups/<time>-upgrade-from-<version>/`, and tags the running image `<project>-app:<version>-rollback`.
3. Checks out the release and hands over to that release's installer, which adds any settings the release introduced (new secrets are generated; your values are never changed).
4. Builds the new image and checks the configuration while the old app keeps serving.
5. Dumps both databases (`mariadb-dump --single-transaction`) into the backup directory, and stops if a dump is incomplete. `--skip-backup` skips this, for when you take your own backups.
6. If the release changes the MariaDB version, stops the app, gives both databases up to 5 minutes to shut down cleanly, and starts them on the new version, which upgrades its system tables ([DEPLOYMENT.md, Upgrading MariaDB](../deploy/DEPLOYMENT.md#upgrading-mariadb)). Set `MARIADB_IMAGE_TAG` in `.env` to stay on a version for now.
7. Migrates, starts the new release, and checks it as after an install.

It ends with the commands to go back. **Going back restores the previous image and settings only.** Releases do not yet say whether their migrations work with the previous code, so if the old version fails against the migrated database, restore the dump from step 5 ([DEPLOYMENT.md, Backup and Restore](../deploy/DEPLOYMENT.md#backup-and-restore)). Going back to a version before 2.9.139 needs a step before those commands: see [DEPLOYMENT.md, Upgrading an install from before 2.9.139](../deploy/DEPLOYMENT.md#upgrading-an-install-from-before-29139). The installer names the section to follow.

## Taking over an install made by hand

On a host installed from DEPLOYMENT.md (a `.env` or `.env.prod`, containers or a database volume from this checkout), the installer offers to take over instead of installing. It:

- **Refuses** if the containers were started from any compose file other than `docker-compose.prod.yml`. `docker-compose.yml` is a different stack, and the installer leaves such an install alone.
- **Stops** on an install that uses a host Apache instead of the stack's nginx ([DEPLOYMENT.md, Alternative: External Apache Reverse Proxy](../deploy/DEPLOYMENT.md#alternative-external-apache-reverse-proxy)): Apache holds ports 80 and 443, so the port check fails before anything changes. That variant stays a manual install.
- **Keeps every value.** Settings from `.env.prod` move into `.env` (with `.env` winning, as in the stack), and keys the example does not have are kept at the end. `.env.prod` and the old `.env` are saved in `.install-backups/<time>-adopt/`.
- **Keeps the data where it is.** It reads where each data directory is mounted today and writes that into `.env`. If a setting would point a database somewhere other than where its data is, it stops and changes nothing.
- **Copies videos and meshes** out of the app container, where installs from before 2.9.124 kept them.
- **Pins the Compose project name** in `.env`, so the containers, volumes and image keep their names.
- Then backs up both databases and upgrades in place to the checked-out code, as in an upgrade. It says beforehand if MariaDB will move to a new version.

It asks before changing anything; `--yes` answers for it.

## Changing settings later

```bash
./install.sh --reconfigure    # hostname, certificate, LibreOffice
./install.sh --status         # installed and running version, settings, service health
```

`--reconfigure` asks the three questions again with the current values as defaults. A new hostname updates `APP_BASE_URL`, `CORS_ORIGINS` and the Azure redirect URI (update the redirect URIs at your identity provider too) and, with a self-signed certificate, makes a new one for the new name. Changing LibreOffice rebuilds the image. For anything else, edit `.env` and run `docker compose up -d`.

## Without questions

For automation, give every answer up front:

```bash
./install.sh --non-interactive --answers answers.env
```

`answers.env` holds `KEY=value` lines. It is read as text and never run, so `$(...)` is not expanded. A `#` after a space starts a comment; put a value that contains ` #` in quotes. The file must be an ordinary file, not a pipe. The same names work as environment variables, which win over the file.

```bash
MR_INSTALL_HOSTNAME=mindrouter.your-site.edu
# Blank or missing: a self-signed certificate
MR_INSTALL_TLS_CERT=/etc/pki/tls/certs/mindrouter.crt
MR_INSTALL_TLS_KEY=/etc/pki/tls/private/mindrouter.key
MR_INSTALL_DATA_DIR=/srv/mindrouter
# Blank or missing: a password is generated and shown once
MR_INSTALL_ADMIN_PASSWORD=
MR_INSTALL_ADMIN_EMAIL=admin@your-site.edu
MR_INSTALL_LIBREOFFICE=yes
# Take over a manual install (same as --yes)
MR_INSTALL_ADOPT=yes
```

> **If you installed version 2.9.128 to 2.9.151 with a copy of this sample,** [set a new password for `admin`](#secrets). In those versions the sample had comments behind the values, and the installer took the comment as part of the value: an empty password became the comment, which everybody can read here, and a password of your own got the comment attached, so it does not log in.

Missing answers take their defaults. Without `--non-interactive` the installer needs a terminal to ask on, and stops with status 2 if there is none.

`--json` prints one JSON object on standard output when it finishes (progress goes to standard error):

```json
{"status": "ok", "mode": "install", "version": "2.9.128", "url": "https://mindrouter.your-site.edu",
 "certificate": "provided", "libreoffice": true, "data_dir": "/srv/mindrouter",
 "admin_api_key_file": "/opt/MindRouter/.admin_api_key", "admin_username": "admin",
 "admin_password": "only when generated"}
```

`status` is `verify_failed` when the checks after the install failed. On an error, standard output is empty.

| Exit status | Meaning |
|---|---|
| 0 | Done |
| 1 | A step failed (the message and `.install.log` say which); run again to carry on |
| 2 | A bad option or answer |
| 3 | The host is not ready (Docker, Compose, ports, disk) |
| 4 | Refused, to avoid losing data or work: a downgrade, local changes, data that would move, a takeover not confirmed |
| 5 | Installed, but the checks afterwards failed |

## Secrets

- Passwords and keys never appear on a command line, where other users could see them in the process list: the admin password goes to the bootstrap command on standard input, the database dumps read the root password from the container's environment, and the admin key reaches curl through `--config -`.
- `.env` and `.admin_api_key` are mode 600. `.install-state` and `.install.log` hold no secrets.
- The generated admin password is printed, never stored. If it is lost, have another admin reset it from the dashboard, or set a new one through the admin API with the key in `.admin_api_key`. On the gateway host, in the checkout (the first admin has the ID 1; add `-k` if the certificate is self-signed):

  ```bash
  read -rsp "New password, at least 12 characters, without \" and \\: " pw; echo
  curl --config <(printf 'header = "Authorization: Bearer %s"\n' "$(cat .admin_api_key)") \
    -H "Content-Type: application/json" -d @<(printf '{"new_password": "%s"}' "$pw") \
    https://mindrouter.your-site.edu/api/admin/users/1/reset-password
  ```

## When something fails

The message names the step, and `.install.log` has its full output. Fix the cause and run `./install.sh` again: it carries on with the same settings. Common causes:

- **`cannot run docker`**: start Docker (`sudo systemctl enable --now docker`), or add yourself to the `docker` group and log in again.
- **`ports 80 or 443 are in use`**: another web server is running. The message names its service or program when the installer runs as root or can use `sudo` without a password. Stop it, or see [DEPLOYMENT.md, Alternative: External Apache Reverse Proxy](../deploy/DEPLOYMENT.md#alternative-external-apache-reverse-proxy).
- **`nginx is published on 127.0.0.1 only`**: the stack's network publishes ports on the loopback address, so MindRouter answers on the host itself but not to other machines. Docker's `"ip": "127.0.0.1"` setting in `/etc/docker/daemon.json` does not cause this: it covers only Docker's default `bridge` network, and the stack has its own. Look for `com.docker.network.bridge.host_binding_ipv4` in `docker network inspect mindrouter_mindrouter_network` (or your project's network) or in a Compose override file.
- **The build fails**: usually no outbound access to Docker Hub, the Ubuntu archive or PyPI.
- **A database does not become healthy**: `docker compose logs mariadb`. On a host where the data directory already holds a database, the passwords in `.env` must be the ones it was created with.
