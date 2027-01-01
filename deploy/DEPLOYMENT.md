# MindRouter Deployment Guide - Rocky Linux 8

This guide installs the production stack, `docker-compose.prod.yml`, on one gateway host: nginx terminating TLS in front of the app, with MariaDB, an archive MariaDB and Redis on a private Docker network. The commands are for Rocky Linux 8. On another distribution, install Docker Engine and the Compose plugin from Docker's own repository and adapt the package and firewall commands.

> **The installer does Steps 3, 5, 7, 8 and 10 for you.** Do Step 1 (Docker and Git) and, if they apply, Step 4 (the firewall) and Step 6 (SELinux) yourself; the installer reports on both and prints the SELinux commands. Then clone the repository (Step 2) and run `./install.sh`. It asks for everything it needs: the hostname, a certificate (or it makes a self-signed one), the data directory, the admin password, whether to include LibreOffice, and sign-in with your organization's accounts. After a summary and your yes it writes `.env`, builds, migrates, creates the first admin and checks the result. Run it again to upgrade, to set up sign-in, or to change the hostname or certificate; on a host installed by hand from this guide it offers to take the install over. See [docs/installer.md](../docs/installer.md). This guide remains the reference for what each step does, and the way to install if you want to do each step yourself. The Apache variant at the end of this guide is manual only.

## Prerequisites

- A Rocky Linux 8 host with sudo access, and a DNS name pointing at it
- Docker Engine with the Docker Compose plugin **2.24 or later** (`docker compose version`; Step 1 installs both)
- Git
- A TLS certificate and key for that name (Step 5 covers a self-signed pair for testing and Let's Encrypt)

> **Reverse proxy:** The production stack includes an nginx container that handles TLS termination and reverse proxying on ports 80/443. You do **not** need to install a separate web server (Apache, nginx, etc.) on the host. If you prefer to use an external reverse proxy (e.g., Apache httpd), see [Alternative: External Apache Reverse Proxy](#alternative-external-apache-reverse-proxy) below and remove the `nginx` service from `docker-compose.prod.yml`.

> **Request body size limits come from the proxies, not from the app.** The application enforces no body-size ceiling of its own: `MAX_REQUEST_SIZE` exists in `settings.py` and `.env.example`, but nothing in `backend/` reads it, so changing it has no effect. The effective limiter is the gateway proxy: `client_max_body_size 50m` in this repo's `nginx/nginx.conf` (or `LimitRequestBody 52428800` in `deploy/apache-mindrouter.conf` if you run the external-Apache variant). An oversized request gets that proxy's `413 Request Entity Too Large` HTML page, not a JSON error. Easy to forget: the **nginx TLS proxies on each GPU inference node** count too, and get a raw nginx default of 1 MB unless configured. Full-transcript agent clients (Codex/Responses API) exceed 1 MB routinely and will see a 413 from the node proxy. Each inference node carries `/etc/nginx/conf.d/00-body-size.conf` with `client_max_body_size 64m;` (http-level, covers all server blocks). Raise the gateway and the node configs together: every hop in the chain must allow the largest legitimate request.

> **Which Compose file this guide uses.** Every command below names **`docker-compose.prod.yml`**:
>
> ```bash
> docker compose -f docker-compose.prod.yml <command>
> ```
>
> The repository also ships `docker-compose.yml`, a **different** stack (host networking, an `environment:` passthrough block, its own volume layout) whose services have the same names. Both files sit in the same directory, so Compose gives them the same project name: on this host a bare `docker compose up -d` would **replace** your running app, mariadb, mariadb-archive and redis containers with that stack's definitions, not start a second copy. `.env.prod.example` sets `COMPOSE_FILE=docker-compose.prod.yml`, which makes bare commands in this directory use the production stack. Keep that line in your `.env`.

> **Where settings live.** All settings go in **`.env`**, next to `docker-compose.prod.yml`. Compose reads it both to fill in the `${VARIABLES}` in the compose file (the Redis password, the data directories, the worker count, the LibreOffice choice) and as the settings file for every container. Installs from before 2.9.124 kept container settings in `.env.prod`; that file is still read when present, and `.env` wins when both set the same key. See [Upgrading an install from before 2.9.124](#upgrading-an-install-from-before-29124).

## Step 1: Install Dependencies (if needed)

```bash
# Install Docker Engine and the Compose plugin
sudo dnf config-manager --add-repo https://download.docker.com/linux/centos/docker-ce.repo
sudo dnf install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker $USER    # log out and back in for this to apply

# Install Git
sudo dnf install -y git

# Compose must be 2.24 or later
docker compose version
```

## Step 2: Clone Repository

```bash
# Create deployment directory and clone
sudo mkdir -p /opt/mindrouter
sudo chown $USER:$USER /opt/mindrouter
cd /opt/mindrouter

# Clone from GitHub
git clone https://github.com/ui-insight/MindRouter.git .
```

## Step 3: Configure Environment

```bash
# Start from the production example, and keep the file private
cp .env.prod.example .env
chmod 600 .env

# Generate a value for each secret: SECRET_KEY, MYSQL_ROOT_PASSWORD,
# MYSQL_PASSWORD and REDIS_PASSWORD (run it once per secret)
python3 -c "import secrets; print(secrets.token_urlsafe(32))"

# Edit .env with your values
nano .env
```

**Update these values in `.env`:**

- `APP_BASE_URL`: your own public HTTPS origin, e.g. `https://mindrouter.example.com` (scheme and host, no trailing slash or path). Use the same origin in `CORS_ORIGINS`, and in `AZURE_AD_REDIRECT_URI` if you will use Azure sign-in.
- `SECRET_KEY`: a generated secret (the app refuses to start with an example value or fewer than 32 characters).
- `MYSQL_ROOT_PASSWORD`: a generated secret.
- `MYSQL_PASSWORD`: a generated secret, and the **same** password inside `DATABASE_URL` and `ARCHIVE_DATABASE_URL`.
- `REDIS_PASSWORD`: a generated secret. It appears only here: the stack builds the app's Redis URL from it.
- `UVICORN_WORKERS`, `DATABASE_POOL_SIZE` and `DATABASE_MAX_OVERFLOW`: see [Uvicorn Worker Count](#uvicorn-worker-count).
- The host data directories (below).

Values are used as written, except that `$` starts a variable reference, so a literal `$` must be written `$$`. The generated secrets never contain one.

> **`APP_BASE_URL` must be set to *your* hostname before enabling SSO.** Every OIDC and Google redirect URI, and the SAML `Destination`/`Recipient` check, is built from this value and never from request headers. Nothing validates it at startup, so a wrong value never fails loudly: you get a working-looking deployment whose only symptom is a `redirect_uri_mismatch` at the identity provider, which reads like an IdP misconfiguration. Left blank, every SSO login is refused with an error banner (and `sso_app_base_url_missing` in the log); left out of the file entirely, the app uses the placeholder `https://your-domain.example.com`. Set it now, before you configure any provider.

**Host data directories.** The app keeps its files in directories on the host, set in `.env`:

| Variable | Holds | Example value |
|----------|-------|---------------|
| `ARTIFACT_HOST_PATH` | Generated image artifacts served back to users | `/srv/mindrouter/artifacts` |
| `CHAT_FILES_HOST_PATH` | Files uploaded in the chat UI | `/srv/mindrouter/chat_files` |
| `VIDEO_HOST_PATH` | Generated videos | `/srv/mindrouter/video` |
| `MESH_HOST_PATH` | Generated 3D meshes | `/srv/mindrouter/mesh` |
| `LOG_HOST_PATH` | The app's log file, if `LOG_FILE` is set | `/srv/mindrouter/logs` |

Keep them outside the git checkout, so a `git clean` can never delete them. You do not need to create them or change their owner: Docker creates a missing directory, and the stack's `storage-init` service hands each one to uid 1000 (the app's user) before the app starts. A directory left out of `.env` falls back to `/opt/mindrouter/<name>`, the fixed paths the stack used before 2.9.124.

The two databases stay in Docker volumes unless you set `MARIADB_HOST_PATH` and `ARCHIVE_DB_HOST_PATH` (commented out in the example). Set those only on a new install, before the first start: an existing database stays in its volume, and pointing either variable at an empty directory starts an empty database. MariaDB takes ownership of its own directory. Redis data and uploaded branding (logos, favicon) always stay in Docker volumes.

**The archive database.** `ARCHIVE_DATABASE_URL` connects the app to the stack's `mariadb-archive` service. With it set, expired requests, audit content and chats are copied there before they are removed from the main database. Without it the archive database still runs, but nothing is archived: when the retention period ends (90 days by default, **Admin → Retention**), the data is deleted.

**Choose: with or without LibreOffice.** The image includes LibreOffice by default. MindRouter uses it for one thing: letting `/v1/ocr` and `/v1/ocrmd` read Office documents (DOCX, PPTX, XLSX, DOC, PPT, XLS). LibreOffice lays each document out into pages, the way it would print, and the OCR model reads those pages as images, so it keeps the reading order of columns, text boxes, tables and slides, reads text that exists only inside pictures (a scan pasted into a report, a screenshot on a slide), and handles the older binary formats. It is also the largest optional part of the image.

| | With LibreOffice (default) | Without |
|---|---|---|
| OCR of images (PNG, JPEG, WebP, GIF, TIFF, BMP) and PDFs | Yes | Yes |
| OCR of Office documents | Yes | No: refused with `415` and a message asking for a PDF, before any quota is used |
| Chat attachments (DOCX, XLSX, PPTX text) | Yes | Yes (read with Python libraries) |
| Image size | Larger | Smaller (LibreOffice is the largest optional part) |

For many sites leaving it out is a worthwhile trade: users can still OCR an Office document by exporting it to PDF first. To leave it out, set `INSTALL_LIBREOFFICE=false` in `.env`:

```bash
sed -i 's/^INSTALL_LIBREOFFICE=.*/INSTALL_LIBREOFFICE=false/' .env
```

It is a **build** setting: every later build keeps LibreOffice out. To add it back, set it to `true` and rebuild. The value must be `true` or `false`; anything else fails the build.

## Step 4: Configure Firewall

Open HTTP and HTTPS now: a Let's Encrypt certificate (Step 5) needs port 80 to be reachable.

These rules matter for programs running on the host itself, such as certbot in standalone mode or the Apache variant below. Ports Docker publishes, nginx's 80 and 443 among them, go around firewalld (Docker adds a `docker-forwarding` policy), so the rules neither open nor close the stack's nginx. To limit who reaches MindRouter, use the network's firewall.

```bash
sudo firewall-cmd --permanent --add-service=http
sudo firewall-cmd --permanent --add-service=https
sudo firewall-cmd --reload
```

## Step 5: Configure the TLS Certificate

The nginx container reads the certificate chain from `nginx/ssl/fullchain.crt` and the key from `nginx/ssl/server.key`. `nginx/nginx.conf` itself needs no edits: each port has a single server block, so it answers for any hostname. (Editing the tracked file would also get in the way of later upgrades.) `nginx/ssl/` is gitignored.

```bash
cd /opt/mindrouter
mkdir -p nginx/ssl
```

### Option A: Self-signed certificate (testing only)
```bash
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout nginx/ssl/server.key \
  -out nginx/ssl/fullchain.crt \
  -subj "/CN=mindrouter.example.com"
```

### Option B: Let's Encrypt (production)

certbot comes from EPEL, and its standalone mode needs port 80, so get the first certificate before the stack (and its nginx) is running:

```bash
sudo dnf install -y epel-release
sudo dnf install -y certbot
sudo certbot certonly --standalone -d mindrouter.example.com

sudo cp /etc/letsencrypt/live/mindrouter.example.com/fullchain.pem nginx/ssl/fullchain.crt
sudo cp /etc/letsencrypt/live/mindrouter.example.com/privkey.pem nginx/ssl/server.key
```

Let's Encrypt certificates expire after 90 days. Once the stack is running, nginx holds port 80, so renewal has to stop nginx briefly and copy the new files in afterwards. certbot runs scripts in its hook directories on every renewal:

```bash
sudo tee /etc/letsencrypt/renewal-hooks/pre/mindrouter.sh <<'EOF'
#!/bin/sh
docker compose -f /opt/mindrouter/docker-compose.prod.yml stop nginx
EOF
sudo tee /etc/letsencrypt/renewal-hooks/post/mindrouter.sh <<'EOF'
#!/bin/sh
cp /etc/letsencrypt/live/mindrouter.example.com/fullchain.pem /opt/mindrouter/nginx/ssl/fullchain.crt
cp /etc/letsencrypt/live/mindrouter.example.com/privkey.pem /opt/mindrouter/nginx/ssl/server.key
docker compose -f /opt/mindrouter/docker-compose.prod.yml start nginx
EOF
sudo chmod 755 /etc/letsencrypt/renewal-hooks/pre/mindrouter.sh /etc/letsencrypt/renewal-hooks/post/mindrouter.sh

sudo systemctl enable --now certbot-renew.timer
sudo certbot renew --dry-run    # after Step 7, to check the hooks
```

## Step 6: Configure SELinux (if enabled)

```bash
# If you have issues with Docker networking, you may need:
sudo setsebool -P container_manage_cgroup 1
```

## Step 7: Build and Start

On a fresh database the schema must exist before the app starts: the app reads the `backends` table during startup, and on an empty database its workers fail and keep restarting. So start the databases, create the schema in a one-off container, then start everything else:

```bash
cd /opt/mindrouter

# 1. Build the app image (with or without LibreOffice, as chosen in Step 3)
docker compose -f docker-compose.prod.yml build

# 2. Check the configuration, before anything starts (--no-deps: no database
#    needed). Fix every ERROR it lists and run it again.
docker compose -f docker-compose.prod.yml run --rm --no-deps app python -m backend.app.bootstrap check

# 3. Start the databases and Redis, and wait until they are healthy
docker compose -f docker-compose.prod.yml up -d --wait mariadb mariadb-archive redis

# 4. Create the schema (a one-off app container, removed afterwards)
docker compose -f docker-compose.prod.yml run --rm app alembic upgrade head

# 5. Start everything else
docker compose -f docker-compose.prod.yml up -d

# Check status: every service should be running and healthy, except
# storage-init, which exits once it has set up the data directories
docker compose -f docker-compose.prod.yml ps

# View logs
docker compose -f docker-compose.prod.yml logs -f app
```

The configuration check (step 2) reads `.env` the way the app does and reports, without printing any values: example secrets still in place, a `SECRET_KEY` the app would refuse, an `APP_BASE_URL` that is empty, has a path or still names the example host, database URLs whose user, password or database disagree with `MYSQL_*`, a Redis URL whose password differs from `REDIS_PASSWORD`, SSO redirect URIs on another origin, `SESSION_COOKIE_SAMESITE=strict` with SSO, values that are not valid at all (such as a boolean set to `maybe`), and as warnings, a missing `ARCHIVE_DATABASE_URL` or `DEBUG=true`. It exits with status 1 when it finds an error. Run it again after any change to `.env`.

**Alternative to step 4:** let the app migrate itself on first boot, with `RUN_MIGRATIONS=1 docker compose -f docker-compose.prod.yml up -d` in place of steps 4 and 5. It runs `alembic upgrade head` inside the app before anything reads the schema, and concurrent workers wait on a database lock so only one applies it. The one-off container remains the recommendation, because a failed migration there is a plain command failure instead of an app that will not start. `RUN_MIGRATIONS` is read from the shell or `.env` (blank means `false`), never from `.env.prod`; if you put it in `.env`, remove it once the schema is at head.

### Check: with or without LibreOffice

**Admin → OCR** (`/admin/ocr-config`) says whether this image can read Office documents, and the app logs `ocr_office_documents` with `available=true` or `false` at startup:

```bash
docker compose -f docker-compose.prod.yml logs app | grep ocr_office_documents
```

To change your mind later, edit `INSTALL_LIBREOFFICE` in `.env` (see Step 3), then rebuild and restart the app (`docker compose -f docker-compose.prod.yml up -d --build app`). See [Building without LibreOffice](../README.md#building-without-libreoffice) for the full comparison.

## Step 8: Bootstrap the First Admin Account

A fresh database has **no users**. Until an admin exists you cannot reach the
admin dashboard at all, including **Admin → Branding**, which supplies the
institution name used as the SSO button label, and **Admin → Groups**, which
must contain any group you name in an SSO `*_DEFAULT_GROUP` variable. Treat this
step as required, not optional.

Create it with the bootstrap command. At a terminal it asks for the password
twice (at least 12 characters) and prints the new admin's API key:

```bash
docker compose -f docker-compose.prod.yml exec app python -m backend.app.bootstrap admin
```

The key is printed once and cannot be shown again: put it in your password
manager now. It starts with `mr2_` and authenticates the admin API
(`Authorization: Bearer mr2_...`), which Step 9 uses to register nodes.

To script it, pipe the password in and capture the key. Only the key goes to
standard output; every message goes to standard error:

```bash
read -rs -p 'Admin password: ' ADMIN_PASSWORD; echo
( umask 077
  printf '%s\n' "$ADMIN_PASSWORD" | docker compose -f docker-compose.prod.yml exec -T app \
    python -m backend.app.bootstrap admin > ~/mindrouter-admin-api-key )
unset ADMIN_PASSWORD
```

(`printf` is a shell builtin, so the password never appears on a command line,
where `ps` and the shell history would show it.)

What it creates:

- One user, `admin` with the email `admin@mindrouter.local`, in the `admin`
  group, with a quota. Choose others with `--username` and `--email`: use your
  institutional email if you will later sign in with SSO as this account (see
  below).
- One API key for that user, named "Bootstrap key".
- An entry in the admin audit log.

It creates only the **first** admin. If any admin account already exists, or
the name or email is taken, it changes nothing and exits with status 3, so it
is safe to run twice; it never resets a password. It refuses to run (status 4)
until the schema exists and is current (Step 7). `python -m
backend.app.bootstrap --help` lists every exit status.

`scripts/seed_dev_data.py` is for development stacks only: it defaults to the
password `admin123`.

Then, immediately:

1. Log in at `https://your-domain/login` as `admin`.
2. Set **Admin → Branding → Institution / organization name** if you plan to enable SSO: it is what the primary SSO button is labeled with.

### Making an SSO identity the admin

SSO **cannot** produce the first admin on its own: newly provisioned SSO users
land in a **non-admin** group chosen at provision time (the provider's
`*_DEFAULT_GROUP`, default `other`, or for Azure the `jobTitle` mapping to
`students`/`faculty`/`staff`, falling back to `AZURE_AD_DEFAULT_GROUP`).
Nothing promotes a first user, and creating an API key to drive the admin API
requires a principal that does not exist yet. Bootstrap the local `admin` above
first, then use **one** of these. (When the installer sets up a provider during
the first install, it asks for your email address and gives it to `admin`: your
first SSO login then gets that account.)

1. **Email pre-linking (cleanest: do it before your first SSO login).** As the
   local `admin`, create an account (Admin → Users → Create Local User) whose
   email exactly matches your institutional SSO email, and put it in the `admin`
   group. Your first SSO login then *links to that existing account* and keeps
   its group. Order matters: if you log in via SSO first, you get a separate
   non-admin account instead, and you must use option 2.
2. **Promote after the fact.** Log in via SSO once so the account is
   provisioned, then sign in as the local `admin`, open Admin → Users → *your
   SSO user* → Edit, and set **Group** to `admin`. It takes effect on your next
   page load.

Do **not** set a provider's `*_DEFAULT_GROUP` to `admin` as a shortcut: it makes
**every** user from that provider an admin for as long as it is set, and the
group is fixed at provision time, so accounts created meanwhile keep admin after
you change it back. (For Azure it is not even reliable: the `jobTitle` mapping
is consulted first and silently overrides `AZURE_AD_DEFAULT_GROUP`.)

Keep the local `admin` account. It is your way back in if SSO breaks, and an
SSO-provisioned account cannot be given a local password afterwards.

## Single sign-on (optional)

On an install made with the installer, or taken over by it, run `./install.sh`
and choose 2: it shows what to register, checks the values and restarts the app
([docs/installer.md](../docs/installer.md#sign-in-and-groups)). By hand:

SSO is **entirely environment-variable driven**: there is no admin-UI toggle. A
provider is on when its required variables are present in `.env` and off
when they are unset.

- **Azure AD / Entra ID, Google, generic OIDC, and SAML 2.0 are independent**, and any subset can run at once. The login page renders one button per enabled provider.
- **Local username/password login never goes away.** SSO buttons appear alongside the local form, so the admin account from Step 8 remains usable if an IdP breaks.
- **`APP_BASE_URL` must already be correct** (Step 3). Redirect URIs and the SAML `Destination` check are built from it.
- **SAML requires HTTPS.** Its SP-initiated handshake relies on a `SameSite=None; Secure` cookie, which browsers drop over plain HTTP.
- **Keep `SESSION_COOKIE_SAMESITE=lax`** (the example's value). With `strict`, browsers do not send the session cookie on the redirect back from the identity provider, and users land on `/login` again.
- **Button labels come from Admin → Branding**, so complete Step 8 first.
- **Restart after changing any SSO variable**: settings are cached per worker process at startup. This restarts only the app, and nginx, which has to find it again:
  ```bash
  docker compose -f docker-compose.prod.yml up -d --no-deps app
  docker compose -f docker-compose.prod.yml restart nginx
  ```

Per-provider walkthroughs (app registration, claim/attribute mapping, IdP
metadata, JIT provisioning, account-linking rules, and the full variable
reference) are in **[../docs/sso-configuration.md](../docs/sso-configuration.md)**.
Follow that guide for the provider details; this section only covers how SSO
fits into the deployment.

## Step 9: Deploy GPU Sidecar Agents

Each GPU inference node needs a sidecar agent running to report GPU metrics back to MindRouter.

### 9a. Install NVIDIA Container Toolkit

The sidecar container requires GPU access via `--gpus all`. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on each GPU node:

```bash
# RHEL/Rocky Linux
curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
  | sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo
sudo dnf install -y nvidia-container-toolkit

# Debian/Ubuntu
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit

# Configure and restart Docker
sudo nvidia-ctk runtime configure --driver=docker
sudo systemctl restart docker

# Verify GPU access
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

### 9b. Configure Docker daemon network on each GPU node

Docker's default bridge network (`172.17.0.0/16`) can collide with campus or institutional routing. Configure each GPU node to use `10.x.x.x` address space:

```bash
# Create /etc/docker/daemon.json on each GPU node
sudo tee /etc/docker/daemon.json <<'EOF'
{
    "runtimes": {
        "nvidia": {
            "args": [],
            "path": "nvidia-container-runtime"
        }
    },
    "bip": "10.77.0.1/16",
    "default-address-pools": [
        { "base": "10.78.0.0/16", "size": 24 }
    ]
}
EOF

sudo systemctl restart docker
```

### 9c. Deploy the sidecar container

The sidecar requires a `SIDECAR_SECRET_KEY` for authentication. Generate one per node, in a root-only env file:

```bash
ssh user@gpu-server

sudo mkdir -p /etc/mindrouter
python3 -c "import secrets; print('SIDECAR_SECRET_KEY=' + secrets.token_hex(20))" | sudo tee /etc/mindrouter/sidecar.env
sudo chmod 600 /etc/mindrouter/sidecar.env
```

Build and deploy the sidecar directly from GitHub on each GPU server. Build the release tag that matches your gateway, so the two stay in step (`main` builds the latest code). In production, bind the container to localhost only and use nginx as a reverse proxy.

```bash
# Build a release tag directly from GitHub (no clone needed). The context is
# <repository>#<tag or branch>:<directory>.
docker build -t mindrouter-sidecar:v2.9.124 \
  -f Dockerfile.sidecar \
  https://github.com/ui-insight/MindRouter.git#v2.9.124:sidecar

# Run bound to localhost only (nginx will proxy external traffic)
docker run -d --name gpu-sidecar \
  --gpus all \
  -p 127.0.0.1:18007:8007 \
  --env-file /etc/mindrouter/sidecar.env \
  --restart unless-stopped \
  mindrouter-sidecar:v2.9.124
```

To upgrade an existing sidecar, build the new tag the same way, then replace the container:

```bash
docker stop gpu-sidecar && docker rm gpu-sidecar
docker run -d --name gpu-sidecar \
  --gpus all \
  -p 127.0.0.1:18007:8007 \
  --env-file /etc/mindrouter/sidecar.env \
  --restart unless-stopped \
  mindrouter-sidecar:<new tag>
```

### 9d. Configure nginx reverse proxy

Install nginx and create a proxy config so MindRouter can reach the sidecar on port 8007:

```bash
# Install nginx (Rocky Linux / RHEL)
sudo dnf install -y nginx
sudo systemctl enable --now nginx

# Create sidecar proxy config
sudo tee /etc/nginx/conf.d/sidecar-proxy.conf <<'EOF'
server {
    listen 8007;
    listen [::]:8007;
    server_name _;

    location / {
        proxy_pass http://127.0.0.1:18007;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Sidecar-Key $http_x_sidecar_key;
        proxy_set_header X-MindRouter-Server-Key "";
        proxy_connect_timeout 5s;
        proxy_read_timeout 10s;
    }
}
EOF

# With SELinux enforcing, nginx may listen on 8007 and connect to the
# sidecar only after these (otherwise: 502, "Permission denied" in its log)
sudo setsebool -P httpd_can_network_connect 1
sudo semanage port -a -t http_port_t -p tcp 8007

# Let the gateway reach port 8007
sudo firewall-cmd --permanent --add-port=8007/tcp && sudo firewall-cmd --reload

sudo systemctl reload nginx
```

Verify the sidecar is reachable:

```bash
# Locally
curl -H "X-Sidecar-Key: your-generated-key" http://localhost:8007/health

# From MindRouter server
curl -H "X-Sidecar-Key: your-generated-key" http://gpu-server.example.com:8007/health
```

### 9e. Register the node in MindRouter

Include the same key that was set as `SIDECAR_SECRET_KEY` on the sidecar:

```bash
curl -X POST https://mindrouter.example.com/api/admin/nodes/register \
  -H "Authorization: Bearer admin-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "gpu-server-1",
    "hostname": "gpu1.example.com",
    "sidecar_url": "http://gpu1.example.com:8007",
    "sidecar_key": "your-generated-key"
  }'
```

Or use the admin dashboard at `/admin/nodes`.

To let nobody but MindRouter use the servers on this node, give it a server key: see [docs/server-keys.md](../docs/server-keys.md).

### Register backends on the node:

```bash
# Backend using all GPUs on the node
curl -X POST https://mindrouter.example.com/api/admin/backends/register \
  -H "Authorization: Bearer admin-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "ollama-gpu1",
    "url": "http://gpu1.example.com:11434",
    "engine": "ollama",
    "max_concurrent": 4,
    "node_id": 1
  }'

# Backend using specific GPUs (for multi-backend nodes)
curl -X POST https://mindrouter.example.com/api/admin/backends/register \
  -H "Authorization: Bearer admin-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "vllm-gpu1-01",
    "url": "http://gpu1.example.com:8000",
    "engine": "vllm",
    "max_concurrent": 16,
    "node_id": 1,
    "gpu_indices": [0, 1]
  }'
```

**Note:** `gpu_indices` is optional. Omit it to assign all GPUs on the node to the backend. Use it when multiple backends share the same physical server and you want each to report telemetry only for its assigned GPUs.

## Step 10: Verify Deployment

```bash
# Every service running and healthy (storage-init: exited with code 0)
docker compose -f docker-compose.prod.yml ps

# The app's health, from inside its container (the app has no host port)
docker compose -f docker-compose.prod.yml exec app curl -fsS http://localhost:8000/healthz

# Through nginx (add -k only for a self-signed certificate)
curl -fsS https://mindrouter.example.com/healthz

# The archive database is connected: expect archive_db_initialized,
# not archive_db_init_failed
docker compose -f docker-compose.prod.yml logs app | grep archive_db_

# Readiness: database and schema true (backends turns true once Step 9
# registers a healthy backend)
docker compose -f docker-compose.prod.yml exec app curl -fsS http://localhost:8000/readyz

# Test OpenAI-compatible endpoint
curl -X POST https://mindrouter.example.com/v1/chat/completions \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3.2", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok."}]}'

# Test Anthropic-compatible endpoint
curl -X POST https://mindrouter.example.com/anthropic/v1/messages \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3.2", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok."}]}'

# Verify sidecar connectivity (from MindRouter server)
curl -H "X-Sidecar-Key: your-generated-key" http://gpu1.example.com:8007/health

# Verify node appears in telemetry
curl -H "Authorization: Bearer admin-api-key" \
  https://mindrouter.example.com/api/admin/telemetry/overview
```

**Firewall note:** The MindRouter server needs network access to each GPU node's sidecar port (default 8007). Ensure firewall rules allow this traffic between the gateway and GPU nodes.

## Uvicorn Worker Count

The stack runs `UVICORN_WORKERS` uvicorn worker processes, set in `.env` (2 if unset; the example sets 4). About one worker per CPU core is a reasonable start. Each worker is a separate process with its own memory and its own database connection pool, so too many workers on a small VM cause memory pressure, and the pool sizes must be kept in step (see the next section). After changing it, restart the app with `docker compose -f docker-compose.prod.yml up -d app`.

## MariaDB Tuning

The file `mariadb/custom.cnf` contains production tuning parameters that are mounted into the MariaDB container:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `innodb_buffer_pool_size` | `2G` | Adjust based on available RAM (typically 50-70% of total) |
| `innodb_log_file_size` | `512M` | Larger log files improve write performance |
| `innodb_io_capacity` | `2000` | Tune for SSD-backed storage |
| `max_connections` | `512` | Each uvicorn worker has its own connection pool, so keep `UVICORN_WORKERS × (DATABASE_POOL_SIZE + DATABASE_MAX_OVERFLOW)`, plus admin clients, well under this. The example: 4 × (20 + 25) = 180; the reference deployment runs 8 × (20 + 25) = 360. Exceeding it turns one overloaded worker into "Too many connections" (error 1040) for everyone: see `docs/ocr-load-guard-deploy-notes.md` |
| `slow_query_log` | `1` | Logs queries taking longer than 2 seconds (`long_query_time`) |

Operators should adjust `innodb_buffer_pool_size` based on available RAM on the database host. On a dedicated MariaDB server, 50-70% of total RAM is a reasonable target.

Keep `character_set_server = utf8mb4` and `collation_server = utf8mb4_unicode_ci` in both `custom.cnf` and `archive.cnf`. Tables take their database's default collation, which comes from that setting. Without it, MariaDB 11.5 and later create new tables as `utf8mb4_uca1400_ai_ci`, and queries that join them with existing tables fail with error 1267 ("Illegal mix of collations").

## Nginx Configuration

Key nginx parameters in the production config that operators may need to adjust:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `client_max_body_size` | `50m` | Maximum upload/request body size. This is the deployment's effective limit: the app enforces none of its own. **Admin → OCR** allows an upload limit up to 500 MB (100 MB by default); a limit above about 50 MB (about 37 MB for a base64 JSON upload) also needs this raised |
| `proxy_read_timeout` | `780s` | Must exceed the app's worst-case request lifetime |
| `proxy_send_timeout` | `780s` | Timeout for sending data to the proxied server |
| `proxy_connect_timeout` | `60s` | Timeout for establishing a connection to the backend |

The shipped `780s` read/send timeouts cover the app's worst case: a wait for a free backend (`BACKEND_REQUEST_TIMEOUT` / 2, 150s by default) plus either `BACKEND_RETRY_MAX_ATTEMPTS` (default 3) attempts of `BACKEND_REQUEST_TIMEOUT_PER_ATTEMPT` (default 180s), or one image job of `BACKEND_IMAGE_REQUEST_TIMEOUT` (default 600s). A transcription can wait 120s and then take 600s. If you raise those settings, raise `proxy_read_timeout` to stay ahead of them; otherwise nginx cuts the connection before the backend answers.

After editing `nginx/nginx.conf`, apply it with `docker compose -f docker-compose.prod.yml exec nginx nginx -s reload`.

## Docker Network Subnet

The stack's network (`mindrouter_network`) gets its subnet from Docker's default address pools, usually a `172.x` range. If that range is routed on your campus or institutional network, the gateway may be unable to reach GPU nodes or identity providers in it. Move Docker's pools on the gateway host the same way as on the GPU nodes (Step 9b, `default-address-pools` in `/etc/docker/daemon.json`) before the first start, or give the network an explicit subnet in `docker-compose.prod.yml`:

```yaml
networks:
  mindrouter_network:
    driver: bridge
    ipam:
      config:
        - subnet: 10.101.0.0/16
```

Changing the subnet of an existing network requires removing it, which means stopping the stack (`docker compose -f docker-compose.prod.yml down`, which keeps volumes) first.

## Services in the Stack

| Service | What it does |
|---------|--------------|
| `nginx` | TLS termination and reverse proxy on ports 80 and 443. Restarted automatically whenever compose recreates the app |
| `storage-init` | Runs once before the app and hands the host data directories to uid 1000, then exits |
| `app` | The MindRouter gateway (uvicorn, `UVICORN_WORKERS` processes). No host port: nginx reaches it on the internal network |
| `mariadb` | The main database (MariaDB 12.3, see [Upgrading MariaDB](#upgrading-mariadb)) |
| `mariadb-archive` | The archive database (port 3307, same version), used when `ARCHIVE_DATABASE_URL` is set |
| `redis` | Rate limits, queues and shared state, password-protected |

GPU sidecar agents do not run here: they run on each GPU node (Step 9). Container output is rotated by Docker (50 MB per file, 5 files per container).

## Ongoing Operations

### View Logs
```bash
# Application logs
docker compose -f docker-compose.prod.yml logs -f app

# nginx access and error logs
docker compose -f docker-compose.prod.yml logs -f nginx
```

The app always logs to its container output. Setting `LOG_FILE=/var/log/mindrouter/app.log` in `.env` adds a copy in `LOG_HOST_PATH`, which nothing rotates. If the app cannot open that file it keeps running, logs to its container output only, and logs `log_file_unavailable`.

### Restart Services
```bash
# Restart app only
docker compose -f docker-compose.prod.yml restart app

# Restart everything
docker compose -f docker-compose.prod.yml restart
```

### Update Application

If the installer set up this host, run `./install.sh` and choose 1: it does all of this, including the database backups, and prints how to go back ([docs/installer.md, Upgrading](../docs/installer.md#upgrading)). By hand:

Build the new image while the old one keeps serving, back up, migrate the schema, and only then recreate the app:

```bash
cd /opt/mindrouter

# 1. Keep the current image for a rollback, and note the current commit
docker tag "$(docker compose -f docker-compose.prod.yml images -q app)" mindrouter-app:rollback
git rev-parse HEAD > ../mindrouter-rollback-commit

# 2. Get the new code (a release tag, or the main branch)
git fetch origin
git checkout v2.9.124          # or: git checkout main && git pull --ff-only

# 3. Build the new image (the running app is not touched), and check the
#    configuration against it: a new release may check more
docker compose -f docker-compose.prod.yml build app
docker compose -f docker-compose.prod.yml run --rm --no-deps app python -m backend.app.bootstrap check

# 4. Back up both databases (see Backup and Restore below)

# 5. Migrate the schema in a one-off container, and confirm it is current
docker compose -f docker-compose.prod.yml run --rm app alembic upgrade head
docker compose -f docker-compose.prod.yml run --rm app python -m backend.app.bootstrap schema

# 6. Recreate what changed (nginx restarts with the app)
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps
```

The schema command exits with status 0 when the database matches the new image, 1 when migrations are still pending (or there is no schema), 5 when a newer release migrated the database, and 6 when it cannot reach the database. The app runs the same check at startup and logs `schema_current`, or an error (`schema_behind`, `schema_missing`, `schema_ahead`) that names the revisions and the fix; `/readyz` reports it as `"schema": false`.

Read the release notes before upgrading, and see [Upgrading an install from before 2.9.154](#upgrading-an-install-from-before-29154), [before 2.9.153](#upgrading-an-install-from-before-29153), [before 2.9.152](#upgrading-an-install-from-before-29152), [before 2.9.151](#upgrading-an-install-from-before-29151), [before 2.9.146](#upgrading-an-install-from-before-29146), [before 2.9.144](#upgrading-an-install-from-before-29144), [before 2.9.143](#upgrading-an-install-from-before-29143), [before 2.9.142](#upgrading-an-install-from-before-29142), [before 2.9.141](#upgrading-an-install-from-before-29141), [before 2.9.140](#upgrading-an-install-from-before-29140), [before 2.9.139](#upgrading-an-install-from-before-29139), [before 2.9.138](#upgrading-an-install-from-before-29138), [before 2.9.127](#upgrading-an-install-from-before-29127) and [before 2.9.124](#upgrading-an-install-from-before-29124) when crossing those versions. When a release changes the MariaDB version, step 6 also upgrades both databases: follow [Upgrading MariaDB](#upgrading-mariadb) for that step.

Going back to a version before 2.9.146 needs a step first if a server asks for its server key or a sidecar uses it: see [Upgrading an install from before 2.9.146](#upgrading-an-install-from-before-29146). Going back to a version before 2.9.139 always needs one: see [Upgrading an install from before 2.9.139](#upgrading-an-install-from-before-29139), or [before 2.9.138](#upgrading-an-install-from-before-29138) when going back that far.

To roll back, check out the previous commit and run the previous image: `git checkout "$(cat ../mindrouter-rollback-commit)"`, `docker tag mindrouter-app:rollback <project>-app` (the image name `docker compose -f docker-compose.prod.yml images app` shows), then `docker compose -f docker-compose.prod.yml up -d`. A rollback does not undo migrations; if the new release changed the schema in a way the old code cannot use, restore the backup from step 4.

### Backup and Restore

Dump each database with `mariadb-dump --single-transaction --quick`, which takes a consistent snapshot without locking tables, so the app keeps serving. (MariaDB images since 11.0 have no `mysqldump` or `mysql` commands.) The commands run inside the database containers, which already have the root password in their environment:

```bash
cd /opt/mindrouter
set -o pipefail
backup=/srv/mindrouter/backups; ts=$(date +%Y%m%d-%H%M%S)
mkdir -p "$backup" && chmod 700 "$backup"

# Main database
docker compose -f docker-compose.prod.yml exec -T mariadb sh -c \
  'exec mariadb-dump --single-transaction --quick --routines --events -uroot -p"$MYSQL_ROOT_PASSWORD" mindrouter' \
  | gzip > "$backup/mindrouter-$ts.sql.gz" || echo "MAIN DATABASE BACKUP FAILED"

# Archive database
docker compose -f docker-compose.prod.yml exec -T mariadb-archive sh -c \
  'exec mariadb-dump --single-transaction --quick --routines --events -uroot -p"$MYSQL_ROOT_PASSWORD" mindrouter' \
  | gzip > "$backup/mindrouter-archive-$ts.sql.gz" || echo "ARCHIVE DATABASE BACKUP FAILED"

ls -l "$backup"    # an empty or tiny .sql.gz means the dump failed
```

Also back up:

- `.env` (and `.env.prod`, if you still have one): the secrets. Without them the databases cannot be opened by a new install.
- The host data directories (`ARTIFACT_HOST_PATH`, `CHAT_FILES_HOST_PATH`, `VIDEO_HOST_PATH`, `MESH_HOST_PATH`).
- The branding volume, which holds uploaded logos and the favicon:
  ```bash
  docker run --rm -v "$(docker volume ls -q | grep '_branding_data$')":/data:ro \
    -v "$backup":/backup busybox tar czf "/backup/branding-$ts.tar.gz" -C /data .
  ```

To restore a database, stop the app first so nothing writes during the restore:

```bash
docker compose -f docker-compose.prod.yml stop app
gunzip -c /srv/mindrouter/backups/mindrouter-<timestamp>.sql.gz \
  | docker compose -f docker-compose.prod.yml exec -T mariadb sh -c \
    'exec mariadb -uroot -p"$MYSQL_ROOT_PASSWORD" mindrouter'
docker compose -f docker-compose.prod.yml start app
```

### Upgrading MariaDB

The production stack pins one tested MariaDB version for both databases: 12.3, the current long-term release, supported until June 2029. A release that moves the pin says so in its notes. `MARIADB_IMAGE_TAG` in `.env` overrides the pin, for example to stay on the current version until you have a backup.

The image finishes an upgrade by itself (`MARIADB_AUTO_UPGRADE=1` in the stack). On the first start with a newer version, it backs up the system tables to `system_mysql_backup_<old version>.sql.zst` in the data directory, runs `mariadb-upgrade` on them, and leaves MindRouter's tables untouched. MindRouter's schema is identical on 11.x and 12.3, so no migration is involved.

Upgrade during a quiet period: the app is down while the databases restart.

```bash
cd /opt/mindrouter

# 1. Back up both databases (see Backup and Restore above)

# 2. Stop the app, then the databases. Give MariaDB time to shut down cleanly:
#    a new major version should start from a clean shutdown, not a crash
docker compose -f docker-compose.prod.yml stop app
docker compose -f docker-compose.prod.yml stop -t 300 mariadb mariadb-archive

# 3. Start the databases on the new version and wait until both are healthy
docker compose -f docker-compose.prod.yml up -d mariadb mariadb-archive
docker compose -f docker-compose.prod.yml ps mariadb mariadb-archive

# 4. Each log should end the upgrade with "Finished mariadb-upgrade"
docker compose -f docker-compose.prod.yml logs mariadb | grep -i -E 'upgrade|error'
docker compose -f docker-compose.prod.yml logs mariadb-archive | grep -i -E 'upgrade|error'

# 5. The schema should still be current, then start everything
docker compose -f docker-compose.prod.yml run --rm app python -m backend.app.bootstrap schema
docker compose -f docker-compose.prod.yml up -d
```

Optionally, check every table afterwards (it reads each table, so it takes a while on a large database, but changes nothing):

```bash
docker compose -f docker-compose.prod.yml exec mariadb sh -c \
  'exec mariadb-check --check-upgrade -uroot -p"$MYSQL_ROOT_PASSWORD" --databases mindrouter'
```

**Going back.** MariaDB cannot run an upgraded data directory on an older version, so going back means restoring the backup from step 1 into an empty data directory. Leave the upgraded one where it is: set `MARIADB_IMAGE_TAG` to the old version and `MARIADB_HOST_PATH` (and `ARCHIVE_DB_HOST_PATH`) to new, empty directories in `.env`, start the databases, restore the dumps as in Backup and Restore, then start the app.

## Upgrading an install from before 2.9.154

[Update Application](#update-application) works unchanged; there is no schema change, and nothing has to be set. This release changes the installer.

- **`./install.sh` on a running install now shows a menu** at a terminal: upgrade (Enter), sign-in and groups, other settings, status. This upgrade itself still starts at once, because the old version starts it.
- **Scripts that run `./install.sh` at a terminal need `--non-interactive`**, for an upgrade and for a first install. With it they work as before.
- **`./install.sh --sso` sets up sign-in and groups**, once this upgrade is done. What you have set up by hand stays, and appears there.
- **A change that fails is put back.** That also holds for `--reconfigure`, which restarts only the app and nginx now.
- **`MR_INSTALL_LIBREOFFICE` must be yes or no.** Anything else stops with status 2; it used to count as no.
- **The configuration check warns** when Microsoft Entra is on without a client secret. It does not stop the upgrade.
- **Going back:** the backup of the upgrade has the `.env` from before it. Sign-in settings you make afterwards are not in it, so keep a copy of the present `.env` and take the `AZURE_AD_`, `GOOGLE_SSO_`, `OIDC_SSO_` and `SAML_` lines from it.

## Upgrading an install from before 2.9.153

[Update Application](#update-application) works unchanged. The migration (101) adds five columns to `users` and takes a moment. Nobody changes groups, and nothing has to be set.

- **New and off:** Microsoft Entra groups and app roles can decide which MindRouter group a person is in, under **Admin → Groups → Change**. See [Entra groups and MindRouter groups](../docs/sso-configuration.md#entra-groups-and-mindrouter-groups).
- **Groups chosen by an administrator are marked,** so that rules you may add later do not move these people. For choices made before this version the migration looks in the admin audit log, and counts everybody in a group that sign-in never gives by itself. A few people can be marked too many. Once there is a rule, their page under **Admin → Users** shows it and can undo it; the admin API does at any time (`pinned_group_id` in `GET` and `PATCH /api/admin/users/{id}`).
- **Going back:** set **Who decides** to MindRouter first. An older version ignores the new columns and they can stay. Groups you choose with the older version are not marked, so note whom you move. If Entra rules were in use before, or will be when you return, choose these groups once more right after you return, before the people sign in again and whatever **Who decides** is set to: `PATCH /api/admin/users/{id}` with the `group_id` you chose. Otherwise an earlier choice can come back, or a rule can move them. Do not run `alembic downgrade 100` for this: it forgets which groups rules had given, and the next upgrade would count those as chosen by an administrator.

## Upgrading an install from before 2.9.152

[Update Application](#update-application) works unchanged; there is no schema change.

**Only if you first installed with `./install.sh --answers` (2.9.128 to 2.9.151) and a copy of the sample answers file from the guide:** set a new password for `admin`. The sample had a comment behind the password, and the installer took it as part of the password. If you had left the password empty, the comment is the password, and everybody can read it in the guide. If you had entered one, it does not log in, because the comment is attached to it.

- **Set the new password** on the gateway host with the admin API key; no login is needed. The command is in [docs/installer.md, Secrets](../docs/installer.md#secrets).
- **Look for logins that were not yours** under Admin → Admin Audit (`auth.login_success`). If there are any, also check the users, the admins and the API keys. A new password does not end a session that is open already (it lasts up to 7 days); a new `SECRET_KEY` in `.env`, then `docker compose up -d`, signs everybody out.

Comments in the answers file are now read as comments. A wrong certificate path, an answers file that cannot be read, and a data directory with ` #` in it now stop the installer before it writes anything.

## Upgrading an install from before 2.9.151

[Update Application](#update-application) works unchanged; there is no schema change, and nothing to set. The rest is only about embedding models on Ollama servers.

- **Ollama 0.2.6 or newer** is needed for embeddings.
- **Embeddings stored from lists have to be made again.** Before, only the first text of each list was embedded.
- **All embeddings have length 1.** Before, some models, such as `nomic-embed-text`, gave another length. Cosine similarity is the same for old and new ones; who compares by dot product or Euclidean distance has to make the stored ones again.
- **Tokens are the server's count** (from Ollama 0.3.1) instead of an estimate, so what counts against quotas can change.
- **A model that Ollama calls an embedding model** (`bge-m3`, `all-minilm`) is one now. It is no longer in the chat page's list.

## Upgrading an install from before 2.9.146

Nothing has to be done. The upgrade adds an empty column for a key per server (migration 100), and without keys MindRouter works as before.

- **New: a server can refuse everybody but MindRouter.** See [docs/server-keys.md](../docs/server-keys.md).
- **A server that answers 401 or 403** is no longer passed on to the user as such, because it means MindRouter's access and not the user's key. Another server of the model takes the request, or the user gets a server error (503 or 502).
- **Going back:** a version before 2.9.146 sends no key. First follow docs/server-keys.md, "Undo": set every server that asks for one to `address` or `log`, and enter the key of a sidecar that uses the server key. Otherwise they refuse MindRouter after going back. The new column can stay.

## Upgrading an install from before 2.9.144

[Update Application](#update-application) works unchanged; there is no schema change, and nothing to set. The sidecars do not need an update; the version mismatch that Admin → Nodes then shows is harmless.

- **What a model server reports about itself is checked,** as for sidecars since 2.9.143. MindRouter reads at most 4 MB per answer (1 MB for the details of one Ollama model) and takes at most 1,000 models per server, and `BACKEND_HEALTH_TIMEOUT` (5 seconds) is now the time for a whole answer, not for each part of it. Compressed answers are refused; MindRouter does not ask for them. Answers to users' requests have no new limits.
- **When a server becomes unhealthy, the app's log says why** (`backend_unhealthy`). If that is a timeout after the update, raise `BACKEND_HEALTH_TIMEOUT`. If models are missing, look for `models_skipped` and `get_models_failed`. `ollama_show_timeout` means that the models are there, but the details of some, such as tools and vision, are missing until the next refresh.
- **Pages show names, titles, file names and error messages as plain text.** Reload pages that were open during the update.
- **An answer on the chat page can no longer contain its own styles, classes or form fields.** Text, tables, task lists, code, formulas and images look the same.
- **Links of a model** (Admin → Models) must start with `http://`, `https://` or `/`; others are no longer saved or shown.
- **An uploaded SVG logo** is downloaded when somebody opens its address directly. On the pages it looks the same.
- The chat page loads DOMPurify 3.5.2 from `cdn.jsdelivr.net`, with a checksum. If you serve these libraries from a mirror, add this version there.

## Upgrading an install from before 2.9.143

[Update Application](#update-application) works unchanged; there is no schema change, and nothing to set. The sidecars do not need an update; the version mismatch that Admin → Nodes then shows is harmless.

- **What a sidecar reports is checked.** MindRouter accepts at most 1 MB of data per answer, allows `SIDECAR_TIMEOUT` for all of it, and takes at most 64 GPUs per node. A value that cannot be a measurement, such as a utilization above 100 %, is shown as missing. If a node has no GPU data after the update, look for messages that start with `sidecar_` in the app's log.
- **Database errors no longer list the values of the failed statement,** in the log or on a page: a value can be a prompt or a key. The database's own message can still quote one, such as a name that already exists. `DATABASE_ECHO=true`, which logs every statement for debugging, lists them again.
- **The admin audit log no longer contains keys.** Before, setting a node's `sidecar_key` with `PATCH /api/admin/nodes/{id}` stored the new key there as readable text, also for read-only auditors. Changes on the Nodes page did not.

If you have set keys through the API, look for them in the log:

```bash
docker compose -f docker-compose.prod.yml exec -T mariadb sh -c \
  'exec mariadb -uroot -p"$MYSQL_ROOT_PASSWORD" mindrouter' <<'EOF'
SELECT id, timestamp, entity_id AS node_id FROM admin_audit_log
WHERE action = 'node.update' AND JSON_VALUE(after_value, '$.sidecar_key') <> '[hidden]';
EOF
```

If this lists any entries, give these nodes a new key, on the server and on Admin → Nodes. Then remove the old keys from the log:

```bash
docker compose -f docker-compose.prod.yml exec -T mariadb sh -c \
  'exec mariadb -uroot -p"$MYSQL_ROOT_PASSWORD" mindrouter' <<'EOF'
UPDATE admin_audit_log SET after_value = JSON_REPLACE(after_value, '$.sidecar_key', '[hidden]')
WHERE action = 'node.update' AND JSON_VALUE(after_value, '$.sidecar_key') <> '[hidden]';
EOF
```

## Upgrading an install from before 2.9.142

[Update Application](#update-application) works unchanged; there is no schema change, and nothing to set. Streamed answers now say more about how they ended, so programs and the request log can look different:

- **Errors that a model server reports in the middle of a streamed answer** reach the client on every address, and the request is recorded as failed. Before, the answer just ended on most addresses, and the request always counted as completed. A rise in failed requests after the update can therefore be errors that were there before. As with other failed requests, nothing is charged, and the request log does not keep the partial answer. DLP still scans the prompt.
- **Streamed answers that just stop,** without the model server's mark that they are complete, count as such an error, too. (When the connection to the server breaks, the client's stream breaks off as before.) When nothing had arrived yet, another server is tried. Before, they counted as completed, and a completely empty one was not recorded at all and kept its place on the server for a while.
- **Answers that an Ollama server cut off at the token limit** have `finish_reason` `length` (`max_tokens` on `/v1/messages`, `incomplete` on `/v1/responses`) instead of a normal stop.
- **Tool calls in a streamed answer from an Ollama server** end with `finish_reason` `tool_calls` (`tool_use` on `/v1/messages`) instead of a normal stop, so programs that wait for that reason now run the tool. Several calls in one answer stay separate. Before, they could run together into one invalid call.
- **Tool calls in a streamed `/api/chat` answer from a vLLM server** arrive whole, in one line before the last. Before, each piece arrived as a call of its own, without its arguments. A call whose arguments are incomplete, usually because the token limit cut it off, is left out, and `done_reason` is `length`. vLLM sometimes closes such a call itself, or stops right after its name, and then it looks complete: programs should check that the arguments they need are there.
- **A streamed tool call right after thinking, on `/v1/messages`,** has its own content block, whichever server the model runs on. Before, it had the number of the thinking block, and Anthropic's client lost the tool's arguments or gave them to another call. Each block also ends before the next one starts. Before, tool calls all ended together at the end of the answer.
- **Text in the middle of a streamed tool call:** vLLM can send the line break between two calls, or some thinking, while the arguments of a call are still coming in. It now comes after the call. Before, `/v1/responses` split such a call into two, the second one without a name. The text waits for three pieces at most, so a call that is never completed does not hold back the answer.
- **Tool calls that were cut off, on `/v1/responses`,** have the status `incomplete`, streamed or not. Before, they were always `completed`.
- **Results of tools, on `/v1/responses`:** when the model writes text after its calls, even a line break, the next request keeps it in the same message as the calls. Before, it stood between the calls and their results, and with some chat templates, such as Gemma 4's, the model did not see the results.
- **A `<` at the very end of a streamed answer from a vLLM server,** or before a tool call, is no longer lost.
- **On the chat page,** an answer stays in its own conversation when the user opens another one meanwhile, and goes on there. Before, it was shown in place of the last answer of the other conversation until that one was opened again. Deleting the conversation stops the answer. Send asks the user to wait while a file is being uploaded; before, the question went without the file, and the next question carried it. A double click on the bin icon deletes one conversation, not two.

## Upgrading an install from before 2.9.141

[Update Application](#update-application) works unchanged; there is no schema change. Three endpoints now answer in the format their own API documents. **Programs that were written for the old answers must be changed:**

| Endpoint | Before | Now |
|----------|--------|-----|
| `/v1/completions` | `choices[].message.content`, streamed `choices[].delta.content` | `choices[].text` in both cases |
| `/api/embeddings`, one text | `data[0].embedding` | `embedding` |
| `/api/embeddings`, a list in `input` | `data[].embedding` | `embeddings` |
| `/api/generate`, streamed | `message.content` in each line | `response` in each line |

`/v1/chat/completions` and `/v1/embeddings` did not change, so a program can also switch to those. A streamed `/api/chat` answer from a vLLM server now ends with one complete `done` line, with `done_reason` and the token counts. Before, it had two, and the second, without a `message`, stopped Ollama's Python client with an error.

MindRouter's own request log does not tell who uses the three endpoints: it records them as `/v1/chat/completions`, `/v1/embeddings` and `/api/chat`. The access log of the web server in front does.

## Upgrading an install from before 2.9.140

[Update Application](#update-application) works unchanged; there is no schema change. Check two things before you update:

- **`SECRET_KEY` in `.env` must be your own.** The app now also refuses `your-secret-key-change-in-production`, which earlier versions of `.env.example` contained: anyone could sign a login cookie with it. The configuration check reports it. A new key logs everybody out once.
- **If a severity is set to Block or Redact** (Admin → DLP), that now also applies to `/v1/responses`, `/v1/messages`, `/api/generate`, embeddings and the web chat. Requests that went through there before can now get a `422`. Alert-only installs see no change.

The use agreement, the chat notice and blog posts are now shown without scripts, forms, embedded pages, videos, SVG drawings, `<style>` blocks and images pasted in as `data:` addresses. Ordinary formatting, links, images and tables stay. Look at the agreement and the notice once after the update. This needs a new package, so rebuild the image: on an old image these texts show their HTML tags.

## Upgrading an install from before 2.9.139

[Update Application](#update-application) works unchanged, and the schema change takes no noticeable time. If you use speech, check three things:

- **Max Concurrent of the speech servers** (Admin → Backends) now applies. Before, speech requests ignored it. Requests above it wait, and get a `503` after 30 seconds (text to speech) or 120 (speech to text). A burst at the same instant can still exceed it several times over, so leave room if a server cannot take more.
- **Disabling every registered speech server now stops speech**, also when `voice.tts_url` or `voice.stt_url` names one of them. If the setting names a server that is not registered, speech continues there: clear the setting, or switch speech off on Admin → Chat Config.
- **A text-to-speech request for a model no server has** now gets a `404`. Before, the name was passed on, and a server that ignores it answered. With the provider `openedai` (Admin → Chat Config), read-aloud now asks for `tts-1`, so a server must have that model.

**If a speech, image or video server was saved on Admin → Backends in an earlier version**, check its engine: the form could not show these engines and saved them as Ollama.

**Going back to 2.9.138 needs one more step, before the others.** Decision and extraction requests are now recorded under their own kind, which the old version cannot read: its audit pages fail. While the new image is still in place, stop the app and undo the schema change, which writes the old kind back. It reads every recorded request, so allow a few minutes:

```bash
docker compose -f docker-compose.prod.yml stop app
docker compose -f docker-compose.prod.yml run --rm app alembic downgrade 098
```

To go back further, follow the next section instead: its command undoes this change too.

## Upgrading an install from before 2.9.138

From 2.9.138, a group's requests-per-minute (RPM) limit is read when a request arrives. Before, each account held a copy of it. [Update Application](#update-application) works unchanged, and everyone keeps the limit they had.

People may notice a few things. Video jobs, 3D jobs and scanned PDFs uploaded in chat now count toward the limit, one request each. So does an image prompt sent to the API that the content policy refuses. A streamed request over the limit now gets a 429 instead of an empty answer. And a 429 now has a `Retry-After` header, so clients that honor it, such as the OpenAI Python library, wait and retry by themselves.

**Check who has a limit of their own.** An account whose limit differed from its group's keeps that number as its own, so changes to the group's limit do not reach it. Some may be leftovers from an old group move. This lists them:

```bash
docker compose -f docker-compose.prod.yml exec -T mariadb sh -c \
  'exec mariadb -uroot -p"$MYSQL_ROOT_PASSWORD" mindrouter' <<'SQL'
SELECT u.username, g.name AS user_group, g.rpm_limit AS group_limit, q.rpm_limit_override AS own_limit
FROM quotas q JOIN users u ON u.id = q.user_id JOIN `groups` g ON g.id = u.group_id
WHERE q.rpm_limit_override IS NOT NULL AND u.deleted_at IS NULL ORDER BY g.name, u.username;
SQL
```

To put someone back on the group's limit, clear *Aggregate RPM Limit Override* on their admin page.

**Going back to a version before 2.9.138 needs one more step, before the others.** The old version starts on the new schema, but reads the old copies, which nothing has updated since the upgrade: accounts created since then get 30, and later changes to groups and people are ignored. While the new image is still in place, stop the app and undo the schema change, which writes the current limits back to the accounts:

```bash
docker compose -f docker-compose.prod.yml stop app
docker compose -f docker-compose.prod.yml run --rm app alembic downgrade 092
```

Then roll back: with the commands the installer printed if `./install.sh` did the upgrade, otherwise as described in [Update Application](#update-application). No restore is needed, unless the upgrade also moved MariaDB to a new version (going back to a version before 2.9.127): then follow *Going back* under [Upgrading MariaDB](#upgrading-mariadb) instead, which restores the backup from before the upgrade. Limits set on models do not apply in the old version.

## Upgrading an install from before 2.9.127

2.9.127 moves both databases from MariaDB 11.2, which has had no security fixes since November 2024, to 12.3. The [Update Application](#update-application) procedure upgrades them at its last step (`up -d`), so run that step as described in [Upgrading MariaDB](#upgrading-mariadb), after the backup in step 4. To update MindRouter first and the databases later, add `MARIADB_IMAGE_TAG=11.2` to `.env` before step 6, and remove it when you upgrade.

## Upgrading an install from before 2.9.124

2.9.124 changed how the production stack reads its settings and where it keeps data. An install set up from earlier versions of this guide keeps working, but read this before running the update procedure above.

1. **Settings files.** The stack now reads `.env` as a settings file too. Your `.env.prod` is still read, and `.env` wins when both set the same key. Nothing has to move. If you do move settings from `.env.prod` into `.env` later, **do not copy the `*_HOST_PATH` lines** (`ARTIFACT_HOST_PATH`, `VIDEO_HOST_PATH`, `ARCHIVE_DB_HOST_PATH`). They never took effect from `.env.prod`, because Compose reads them only from `.env`: your data is in `/opt/mindrouter/artifacts` and the `mariadb_archive_data` volume. Copying them would point the stack at different, probably empty, directories.
2. **Check the mounts before recreating anything.** Compare what the running app uses with what the new compose file will use:
   ```bash
   docker inspect --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' \
     "$(docker compose -f docker-compose.prod.yml ps -q app)"
   docker compose -f docker-compose.prod.yml config --format json \
     | python3 -c 'import json,sys; [print(v.get("source"), "->", v["target"]) for v in json.load(sys.stdin)["services"]["app"]["volumes"]]'
   ```
   Every directory that exists today must appear with the same source in the second list (`/data/video` and `/data/mesh` are new, see 3). If not, fix `.env` first.
3. **Videos and meshes are now kept on the host** (`VIDEO_HOST_PATH`, `MESH_HOST_PATH`, default `/opt/mindrouter/video` and `/opt/mindrouter/mesh`). Before, they were inside the app container and were lost whenever it was recreated. To keep the current ones, copy them out of the running container **before** the first recreate:
   ```bash
   app=$(docker compose -f docker-compose.prod.yml ps -q app)
   sudo mkdir -p /opt/mindrouter/video /opt/mindrouter/mesh
   sudo docker cp "$app":/data/video/. /opt/mindrouter/video/
   sudo docker cp "$app":/data/mesh/. /opt/mindrouter/mesh/
   sudo chown -R 1000:1000 /opt/mindrouter/video /opt/mindrouter/mesh
   ```
   (Use your `VIDEO_HOST_PATH` and `MESH_HOST_PATH` instead, if you set them in `.env`.)
4. **Redis.** `REDIS_PASSWORD` must be in `.env` (it already had to be, for any compose command to work). The stack now builds the app's `REDIS_URL` from it, and a `REDIS_URL` in `.env.prod` is ignored.
5. **`RUN_MIGRATIONS`** is read from `.env` or the shell. A value in `.env.prod` never reached the app; delete it there.
6. **`UVICORN_WORKERS` now takes effect**, from `.env`. The stack ran 2 workers whatever `.env.prod` said. If you set it in `.env`, check the pool sizing in [MariaDB Tuning](#mariadb-tuning).
7. **Archiving.** Until now nothing in the stack set `ARCHIVE_DATABASE_URL`, so retention deleted expired data instead of archiving it. Add it (see `.env.prod.example`) to start archiving from now on.
8. **Settings worth checking** in your `.env.prod`: `SESSION_COOKIE_SAMESITE=strict` breaks SSO logins (use `lax`), and `RATE_LIMIT_LOCAL_FALLBACK=false` turns rate limits off whenever Redis is down (use `true`). Add `COMPOSE_FILE=docker-compose.prod.yml` to `.env`.
9. **Leftovers.** The stack no longer mounts `mariadb/encryption/` (database encryption at rest was removed in March 2026; use disk encryption, such as LUKS, instead). Docker may have created empty, root-owned `mariadb/encryption/primary` and `archive` directories in the checkout; they can be deleted.

Then follow [Update Application](#update-application). Container logs are rotated from now on, and `LOG_FILE`, if you set it, now works: `storage-init` creates the log directory with the right owner.

## Troubleshooting

### Container won't start
```bash
# Check logs
docker compose -f docker-compose.prod.yml logs app

# Check the state and exit code of every service
docker compose -f docker-compose.prod.yml ps -a

# Something else holding the ports nginx needs
sudo ss -tlnp | grep -E ':(80|443)\b'

# Is the database schema at this release's revision? (prints the fix if not)
docker compose -f docker-compose.prod.yml run --rm app python -m backend.app.bootstrap schema

# Is the configuration valid?
docker compose -f docker-compose.prod.yml run --rm --no-deps app python -m backend.app.bootstrap check
```

An app that logs `schema_missing` or `schema_behind` at startup, and then fails with an error such as "Table 'backends' doesn't exist" or "Unknown column", needs `alembic upgrade head` (Step 7, or step 5 of Update Application).

### Nginx 502 Bad Gateway
```bash
# Check if app container is running and healthy
docker compose -f docker-compose.prod.yml ps app

# Check app health from inside the Docker network
docker compose -f docker-compose.prod.yml exec nginx wget -qO- http://app:8000/healthz

# nginx resolves the app's address at startup; restart it if the app was
# recreated outside compose
docker compose -f docker-compose.prod.yml restart nginx
```

### Database connection issues
```bash
# Check MariaDB is healthy
docker compose -f docker-compose.prod.yml ps mariadb

# Run a real query from the app container (prints 1)
docker compose -f docker-compose.prod.yml exec app python -c "
from sqlalchemy import create_engine, text
from backend.app.settings import get_settings
with create_engine(get_settings().database_url).connect() as c:
    print(c.execute(text('SELECT 1')).scalar())"
```

## Security Checklist

- [ ] Changed every `CHANGE_THIS` value in `.env`, and `chmod 600 .env`
- [ ] Generated unique SECRET_KEY
- [ ] Configuration check (`python -m backend.app.bootstrap check`) reports no errors
- [ ] First admin created with `python -m backend.app.bootstrap admin` and a strong password
- [ ] Admin API key it printed stored in a secret manager, not left in shell history, deploy logs or a file on the server
- [ ] `APP_BASE_URL` points at this deployment's own hostname (wrong values fail silently and break SSO)
- [ ] SSL certificate installed and working, and renewing (Let's Encrypt)
- [ ] Firewall configured (only 80/443 open)
- [ ] SELinux properly configured
- [ ] Database not exposed externally
- [ ] Redis not exposed externally
- [ ] CORS_ORIGINS set to actual domain
- [ ] Disabled DEBUG mode
- [ ] Database backups scheduled, and a restore tested
- [ ] `/metrics` (Prometheus format, no authentication) is reachable through nginx. If model names and queue depths should not be public, restrict it in `nginx/nginx.conf` with a `location = /metrics` block that allows only your monitoring hosts
- [ ] GPU sidecar containers bound to localhost only (127.0.0.1:18007)
- [ ] Nginx reverse proxy configured on each GPU node (port 8007 → 127.0.0.1:18007)
- [ ] Sidecar agents running on all GPU nodes with unique `SIDECAR_SECRET_KEY`
- [ ] Docker daemon configured with 10.x.x.x address space on all GPU nodes

## Production Security Hardening

### CORS

By default, MindRouter's CORS middleware is configured with `allow_methods=["*"]` and `allow_headers=["*"]`. Restrict `CORS_ORIGINS` in `.env` to your actual domain(s), as a JSON list: `CORS_ORIGINS=["https://mindrouter.example.com"]`.

### Security Headers

The shipped `nginx/nginx.conf` already sends `Strict-Transport-Security`, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy` and a `Content-Security-Policy` that allows the sources the UI needs (inline scripts and `cdn.jsdelivr.net` among them). Do not add a second CSP: browsers enforce both, and a stricter one such as `default-src 'self'` breaks the dashboard and chat UI. If you run the external Apache variant instead, add equivalent headers there; `deploy/apache-mindrouter.conf` sets none of them.

### Session Cookies

Keep `SESSION_COOKIE_SECURE=true` in `.env` for HTTPS deployments, so session cookies are only transmitted over TLS, and `SESSION_COOKIE_SAMESITE=lax` (see [Single sign-on](#single-sign-on-optional)).

---

## Alternative: External Apache Reverse Proxy

If you prefer to use Apache httpd instead of the Docker nginx container:

1. **Remove the nginx service** from `docker-compose.prod.yml` and expose the app port directly:
   ```yaml
   app:
     ports:
       - "127.0.0.1:8000:8000"
   ```

2. **Install and configure Apache:**
   ```bash
   sudo dnf install -y httpd mod_ssl mod_proxy_html
   sudo cp deploy/apache-mindrouter.conf /etc/httpd/conf.d/mindrouter.conf
   # Edit ServerName, SSL cert paths, and ProxyPass target
   sudo nano /etc/httpd/conf.d/mindrouter.conf
   sudo setsebool -P httpd_can_network_connect 1
   sudo systemctl enable --now httpd
   ```

3. Place SSL certificates in the paths specified in the Apache config (typically `/etc/pki/tls/`).

> **Do not run both** the Docker nginx service and a host Apache on ports 80/443: they will conflict.
