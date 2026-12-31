# Server keys: let only MindRouter use a model server

A model server (Ollama, vLLM, speech, images, a scan service) usually answers anybody who can reach it over the network. The *gate* changes that. It is one small file for nginx, the web server that stands in front of the model server. With it, nginx lets in only calls from MindRouter and refuses all others.

The gate can check two things:

- **the address** a call comes from: is it MindRouter's?
- **the server key**: a secret that MindRouter sends with every call to this server, in the header `X-MindRouter-Server-Key`. Every server has a key of its own.

## In short

| Where | What you do |
|---|---|
| MindRouter, on Admin -> Nodes | Create the key and save it (step 1). At the end, press *Check* (step 5). |
| The model server | Put the key into a file (step 1), install the gate (step 2), watch who calls and enter MindRouter's address (step 3), then close the ports (step 4). |
| Another machine | Test that it is refused (step 5). |

Ollama, vLLM and the other model servers need no change, as long as they can be reached only through nginx (see [Before you start](#before-you-start)). A key alone protects nothing: nginx on the server must ask for it.

**Recommended:** watch with the mode `log` for some days, change to `address`, and finish with `both`. Then only calls from MindRouter's address that also have the right key get in. A port that MindRouter uses over plain `http` stays at `address`, because no key is sent there. This is often the sidecar's port 8007, also when the models use `https`.

You need no change in your own nginx files, except in the few cases listed under [Special cases in your own nginx files](#special-cases-in-your-own-nginx-files).

## Before you start

- **nginx is in front of the model server.** If it is not, see [Servers without nginx](#servers-without-nginx).
- **The model server itself listens only on `127.0.0.1`**, the address that is reachable only from the same machine. Otherwise callers can go around nginx. This command lists every port that is open and the program behind it:

  ```bash
  sudo ss -ltnp
  ```

  A line with `127.0.0.1:` or `[::1]:` can be reached only from this machine. A line with `0.0.0.0:`, `*:` or `[::]:` can be reached from the network. Only nginx (and services such as ssh) should be there. If the model server is there too, change its own start settings first: `OLLAMA_HOST` for Ollama, `--host` for vLLM, and for a Docker container publish the port as `127.0.0.1:PORT:PORT`.
- **The server is a node in MindRouter, and its backends are assigned to it.** A backend without a node gets no key. If the server is missing on Admin -> Nodes, register it there (it needs no sidecar), and then choose it as the node of each of its backends on Admin -> Backends.
- **The address in MindRouter starts with `https://`.** MindRouter does not send the key over plain `http`, because anyone on the way could read it. A port with plain `http` can still use the mode `address`.
- **MindRouter is version 2.9.146 or later.** Older versions do not send a key.
- You can run commands with `sudo` on the model server.

Do one server at a time.

## Step 1: put the key on the server

In MindRouter, open Admin -> Nodes and press *Create key* on this server. Copy the key, then save it: MindRouter does not show it again. MindRouter sends it from then on, and a server without the gate ignores it.

On the model server, make a file that only root can read, and open it in an editor:

```bash
sudo install -m 600 /dev/null /etc/nginx/mindrouter-server-keys
sudo nano /etc/nginx/mindrouter-server-keys
```

Write one line: the key in quotes, the word `ok`, and a semicolon.

```nginx
"PASTE-THE-SERVER-KEY-HERE"  ok;
```

A key has 32 to 46 characters: letters, digits, `_` and `-`. Every server gets its own.

## Step 2: install the gate, and only watch

Copy [deploy/nginx/mindrouter-gate.conf](../deploy/nginx/mindrouter-gate.conf) from the MindRouter repository to the server. Then:

```bash
sudo install -m 644 mindrouter-gate.conf /etc/nginx/conf.d/00-mindrouter-gate.conf
sudo nano /etc/nginx/conf.d/00-mindrouter-gate.conf
```

Keep the `00-` at the start of the name: nginx reads the files in the order of their names, and this one should come first.

If your own nginx files have login rules or header lines, read [Special cases in your own nginx files](#special-cases-in-your-own-nginx-files) first. The gate may need one more line there.

Edit only the marked part at the top. List every port that nginx has open on this server (see `sudo ss -ltnp`), all with `log` for now. A port that has nothing to do with MindRouter, such as a web site, gets `off`:

```nginx
map $server_port $mrgate_mode {
    default          unlisted;
    8001             log;
    8002             log;
    443              off;
}
```

Leave the list of addresses empty if you are not sure which address MindRouter calls from. Step 3 shows it.

**If the address in MindRouter starts with `http://`**, MindRouter sends no key there, and the gate can recognise it only by its address. Such a server can use the mode `address`, but not `key` or `both`. Enter MindRouter's address in the list before you go on to step 3. To find it, load the gate as below, press *Check* on Admin -> Nodes and look at the newest lines of the gate log. `key missing` from this address is normal on such a server.

Check the files, and load them only if they are right:

```bash
sudo nginx -t && sudo systemctl reload nginx
```

Answers that are being written at that moment run on to their end.

The mode `log` refuses nothing, with one exception. Ollama has commands that change models: `pull`, `push`, `create`, `copy`, `delete` and a few more. Those are closed at once to everybody but MindRouter, which the gate recognises by the key or by a listed address.

## Step 3: read the log

Wait a few minutes. Then count who called, on which port, and with what:

```bash
sudo awk -F'"' '{print $8, "port " $12, "address " $20, "key " $24, $28, $32}' \
  /var/log/nginx/mindrouter-gate.log | sort | uniq -c | sort -rn
```

```
    214 192.0.2.10 port 8001 address no key ok pass 200
     12 198.51.100.7 port 8001 address no key missing pass 200
```

- **`key ok`**: this is MindRouter, because nobody else has the key. Its address is at the start of the line. Write that address into the list in the gate file, with `yes;` behind it, and reload nginx:

  ```nginx
  geo $mrgate_address {
      default          no;
      192.0.2.10       yes;
  }
  ```

  Calls with a listed address **and** the right key are not written down any more. MindRouter may use several addresses, also an IPv6 one. List them all.
- **`key missing`** from another address: somebody uses the model server directly. This call is refused once you close the port. The last part of each log line names the program:

  ```bash
  sudo grep '"from":"198.51.100.7"' /var/log/nginx/mindrouter-gate.log | tail -n 3
  ```

- **`key missing` from MindRouter's address**: MindRouter does not send the key to this port. If the address in MindRouter starts with `http://`, this is normal: later, give this port the mode `address`. Otherwise check that the backend is assigned to this node, and do not go on before this is solved. A few such lines are normal: every *Check* also asks once without the key. It is a problem when new ones keep coming.
- **`key wrong`**: the key on the server and the key in MindRouter are different.

Watch for some days, so that you also see programs that call only now and then.

On Admin -> Nodes, *Check* still says *No key needed* for the models on this server, because nothing is refused yet. The sidecar shows *Protected* all the time when its key is right, because it asks for a key itself. That says nothing about the gate.

**Services that are only an address in MindRouter's settings** (a scan, decision, extraction, matting or voice server that is not registered as a backend) get the key if exactly one node has a backend or a sidecar with the same host name in its address. The node's field *Hostname* does not count. *Check* and the test before saving do not cover them: look for their port in this log.

## Step 4: close the ports

Change `log` to one of these, first for one port, and later for the others:

| Mode | Who gets in |
|---|---|
| `address` | calls from the listed addresses, with or without a key |
| `key` | calls with the right key, from any address |
| `both` | calls with the right key **from** the listed addresses |

`both` is the strictest, and the recommended setting in the end. `key` is right if MindRouter's address changes from time to time. `address` is right for ports with plain `http`.

List MindRouter's address also when you use `key`. It refuses nothing then, but the log shows it when somebody uses the key from another address.

Reload nginx after each change (`sudo nginx -t && sudo systemctl reload nginx`) and do the test in step 5.

Soon after an upgrade of MindRouter, start with `address`. Change to `key` or `both` when the new version has run well for a while: versions before 2.9.146 send no key, so going back would first mean opening every server again.

When all ports are done, change the word after `default` from `unlisted` to `both` (to `address` if MindRouter uses this server over `http://`). From then on a new port is closed to everybody but MindRouter from the start, even if you forget to list it.

## Step 5: test

On Admin -> Nodes, press *Check*. *Protected* means that the server lets MindRouter in and refuses the same request without the key. In the mode `address` it says *No key needed* for the models, because MindRouter's own address is enough.

What others get, only another machine can show. Run this there, and then on the machine where MindRouter runs. If MindRouter runs in Docker, open a shell in its container first (`docker compose -f docker-compose.prod.yml exec app bash`), so that the calls come from the same address as MindRouter's own.

```bash
URL=https://model-server.example.com:8001/health      # Ollama: .../api/version
ask() { curl -s -o /dev/null -w '%{http_code}\n' "$@" "$URL"; }

read -rs KEY                                          # paste the key and press Enter; nothing is shown
ask                                                   # without a key
printf 'X-MindRouter-Server-Key: wrong\n'     | ask -H @-    # with a wrong key
printf 'X-MindRouter-Server-Key: %s\n' "$KEY" | ask -H @-    # with the right key
unset KEY
```

Done this way, the key does not end up in the list of commands you typed, or in the list of running programs.

These are the right answers. 401 means refused. 200 means let in; it is the answer of the model server.

| Mode | From another machine: no key / wrong key / right key | From MindRouter: no key / wrong key / right key |
|---|---|---|
| `log`, `off` | 200 / 200 / 200 | 200 / 200 / 200 |
| `address` | 401 / 401 / 401 | 200 / 200 / 200 |
| `key` | 401 / 401 / 200 | 401 / 401 / 200 |
| `both` | 401 / 401 / 401 | 401 / 401 / 200 |

This test does not work for the sidecar's port (8007). The sidecar asks for its own key as well, and answers 401 every time. Use *Check* there. If it says *Refused*, look at the new lines of the gate log for this port. Every *Check* also asks once without the key; that leaves one line with `"key":"missing"` (none in the mode `address`), which does not count. If there is another new line with `"gate":"refuse"`, the gate refused. If there is none, the sidecar did: the gate lets in a call with the right key from a listed address and does not write it down.

For an Ollama server, also try to delete a model that does not exist. From another machine and without a key the answer must be 401, also in the mode `log`:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -X DELETE -d '{"model":"no-such-model"}' \
  https://model-server.example.com:8001/api/delete
```

Then look for places that the gate does not cover. This command must print nothing:

```bash
sudo grep '"gate":"refuse","status":"[123]' /var/log/nginx/mindrouter-gate.log
```

A line here is a call that the gate wanted to refuse and that got in all the same. The next section says how that happens and what to do.

## Special cases in your own nginx files

The gate works for all your `server { ... }` blocks without a change. It misses something only where a block has settings of its own for the same thing. Look for them:

```bash
sudo grep -rnE 'proxy_set_header|auth_basic|satisfy|access_log|real_ip|return ' /etc/nginx/ | grep -v mindrouter-gate
```

| Your file has | What happens | What to add |
|---|---|---|
| `proxy_set_header` lines in a `server` or `location` block | The gate works, but the model server gets to see the key. | In the same block: `proxy_set_header X-MindRouter-Server-Key "";` |
| `auth_basic` or `satisfy any` | **The gate does not work there.** Your own rule decides. | At the start of the `server` block: `if ($mrgate_refuse) { return 401; }` |
| `return` in a `location` | nginx gives that fixed answer to everybody. The model server is not reached. | The same `if` line, if the `location` is `/health` or everything (`/`): *Check* may ask there. Otherwise nothing. |
| `access_log` | The gate works, but its log does not show these calls. | Next to it: `access_log /var/log/nginx/mindrouter-gate.log mrgate if=$mrgate_log;` |
| `set_real_ip_from` | nginx believes another machine about who is calling. | See [Another proxy in front](#another-proxy-in-front). |

With the `if` line in place, a `location` with its own `auth_basic` asks for both: the gate must agree, and the user name and password must be right.

## A new port

A port that is not in the list gets the word after `default`:

- **`unlisted`** (as delivered): works like `log`, and writes down every call, also MindRouter's own. MindRouter calls each of its servers every minute or so, so a new port shows up soon:

  ```bash
  sudo grep '"mode":"unlisted"' /var/log/nginx/mindrouter-gate.log | tail -n 5
  ```

- **`both`** (recommended when all ports are listed): the new port is closed from the start. MindRouter gets in; everybody else is refused and written down. Over `http://` MindRouter sends no key, so use `address` there instead.

A mode with a typing error works like `both`.

## Replace a key

For a short time the server accepts two keys, so no call fails.

1. In MindRouter, let it make a new key for this server, and copy it. Do not save it yet.
2. On the server, open `/etc/nginx/mindrouter-server-keys`. Put the new key in the first line. Change the word behind the old key to `old`:

   ```nginx
   "THE-NEW-KEY"  ok;
   "THE-OLD-KEY"  old;
   ```

3. `sudo nginx -t && sudo systemctl reload nginx`
4. In MindRouter, save the new key. MindRouter first asks the server whether it accepts the key.
5. If the sidecar uses this key too, give it the new one now (see [The sidecar](#the-sidecar)).
6. Wait five minutes, until every MindRouter process uses the new key. In the modes `key`, `both` and `log` the server writes down each call with the old key. This command shows the last ones:

   ```bash
   sudo grep '"key":"old"' /var/log/nginx/mindrouter-gate.log | tail -n 3
   ```

   Go on when the newest one is older than a minute. Calls with the old key from an address that is not MindRouter's do not count: somebody else has the key, and that is a reason to hurry.
7. Take the line with the old key out of the file, and reload nginx again. In MindRouter, press *Check*.

If the key was stolen, do not wait: take the old key out in point 2. MindRouter's calls to this server fail until you have done point 4.

If you lost the key: MindRouter cannot show it again, but the server can: `sudo cat /etc/nginx/mindrouter-server-keys`.

## The sidecar

The sidecar is the small program that reports GPU data to MindRouter. It has its own check, with the header `X-Sidecar-Key`. If MindRouter has no separate sidecar key for this server and the sidecar's address starts with `https://`, it sends the server key there as well. **With an `http://` address, keep the separate sidecar key**, and read on at the next paragraph. Otherwise put the server key into the sidecar's settings (`SIDECAR_SECRET_KEY` in `/etc/mindrouter/sidecar.env`), and make the container anew. A restart is not enough: Docker reads that file only when it makes a container.

The sidecar's port (8007) can be in the list of the gate like any other port. If MindRouter uses it over plain `http`, only the mode `address` works there.

The sidecar accepts only one key at a time. When you replace a key that it shares with the server, GPU data is missing from the moment MindRouter has the new key until the sidecar has it too. Models are not affected.

If MindRouter still has a separate key for this sidecar, it goes on using that one. Once the sidecar has the server key, press *Remove sidecar key* on Admin -> Nodes.

## Another proxy in front

If another proxy or load balancer stands between MindRouter and this nginx, every call seems to come from that proxy. **Do not put the proxy's address into the list:** everybody who comes through the proxy would then count as MindRouter.

nginx can take the caller's true address from a header that the proxy adds. These lines go into the `http` part of the nginx settings:

```nginx
set_real_ip_from  192.0.2.20;          # the proxy, and only the proxy
real_ip_header    X-Forwarded-For;
```

This is safe only under two conditions, because anybody can write such a header:

- `set_real_ip_from` names only the proxy itself, never a whole network and never `0.0.0.0/0`. Any machine named there can claim to be MindRouter.
- The proxy adds the caller's address itself (in nginx: `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;`). It must not hand on what the caller wrote. `X-Real-IP` in particular is often handed on unchanged.

Test it from another machine, once directly and once through the proxy, in the mode `address`. Both answers must be 401:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -H 'X-Forwarded-For: 192.0.2.10' -H 'X-Real-IP: 192.0.2.10' \
  https://model-server.example.com:8001/health
```

In the modes `key` and `both` a false address alone does not get anybody in.

## Undo

To open one port again, change its mode to `log` and reload nginx.

To remove the gate:

1. Take out the lines you added to your own files (`$mrgate_refuse`, `mrgate`). nginx does not accept them without the gate.
2. Move the gate file away and reload nginx:

   ```bash
   sudo mv /etc/nginx/conf.d/00-mindrouter-gate.conf /etc/nginx/00-mindrouter-gate.conf.off
   sudo nginx -t && sudo systemctl reload nginx
   ```

3. Then remove the key in MindRouter, if you do not want to use it any more. If the sidecar uses the server key, first enter that key as *Sidecar Secret Key* (Admin -> Nodes, *Edit*), or MindRouter refuses to remove it.

**Before you go back to a MindRouter version older than 2.9.146:**

- Set the ports to `address` or `log`, and also the word after `default` if it is `key` or `both`. Older versions send no server key, so `key` and `both` would refuse them.
- If the sidecar uses the server key, enter that key as *Sidecar Secret Key* as well. Older versions know only that one.

## Servers without nginx

A model server that is reached directly cannot check the key. Either put nginx in front of it on the same machine and let the model server listen only on `127.0.0.1`, or allow its port in the machine's firewall only for MindRouter's address; the firewall checks the address, not the key.

## If something does not work

| What you see | Reason |
|---|---|
| `nginx -t`: `could not build map_hash` | The key is longer than 46 characters. Make a new one. |
| `nginx -t`: `unexpected end of file` in `mindrouter-server-keys` | The semicolon or a quote is missing. |
| `nginx -t`: `invalid number of the map parameters` | A line is not complete, for example the word `ok` is missing. |
| `nginx -t`: `conflicting parameter` | The same key or port is in the list twice. If it was a key, nginx has written it on the screen and into its error log: replace the key. |
| `nginx -t`: `open() ... mindrouter-server-keys failed` | The key file is missing. nginx would not start after a restart of the machine either. |
| `nginx -t`: `"auth_basic" directive is duplicate` | Another file sets `auth_basic` for all servers, perhaps an earlier version of the gate. Only one can stay. |
| `nginx -t` is content, but the change has no effect | Look at `sudo tail /var/log/nginx/error.log`. On systems with SELinux, a file that was moved here from another folder may have the wrong label: `sudo restorecon -v /etc/nginx/mindrouter-server-keys /etc/nginx/conf.d/00-mindrouter-gate.conf`. |
| MindRouter is refused | See the last lines of the gate log. They say whether the address is not listed or the key is wrong or missing. If every call says `wrong`, compare the key file with MindRouter's key; an empty key file has the same effect. |
| nginx's error log says `Too many open files` after a reload | nginx starts one process for each CPU core, and a reload needs twice as many for a moment. On a machine with many cores, write a fixed number into `/etc/nginx/nginx.conf`, for example `worker_processes 16;`. |
| The gate log stays empty | `access_log off;` in `nginx.conf` also switches this log off. |

nginx keeps running with its old settings as long as `nginx -t` finds a mistake. But it would not start again after a restart. So never leave a file with a mistake in place.

## What the gate does not do

- It does not protect the key on a connection whose certificate is not checked. With `INTERNAL_TLS_VERIFY=false`, or without certificate checks for a scan service, somebody who can redirect the connection can read the key.
- It guards only what goes through nginx. Programs on the server itself can still call the model server on `127.0.0.1`.
- A browser that opens a closed port asks for a user name and password. There is none; it is only the way nginx refuses.
- Upper and lower case letters in the key count as the same.
- The key is not in the usual logs. It does show up in the output of `sudo nginx -T`, and in the error log if somebody sets it to `debug`. Do not pass those on.
- The gate log does not hold questions or answers, only the time, address, port, path and program name of a call.
- A call that already runs when you reload nginx goes on under the old rules until it ends.
