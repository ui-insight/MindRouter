"""install.sh at a terminal: what it asks, what it does with the answers, and
what a stop leaves behind.

The installer runs on a real pseudo-terminal, on the pretend host of
installer_host.py. To keep this fast, tests that change nothing share one host,
and tests of a running install share one installed host, put back before each.
"""

import shutil

import pytest

from backend.app.tests.unit.installer_host import HOST, KNOWS_NAMES, OPENSSL, Host, make_cert, mode, openssl

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("openssl") is None,
                                reason="needs git and openssl")

needs_names = pytest.mark.skipif(not KNOWS_NAMES, reason="this openssl cannot say which host a certificate names")
OTHER = "ai.mindrouter-test.edu"
CTRL_C, CTRL_D = "\x03", "\x04"


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


@pytest.fixture(scope="module")
def _untouched(tmp_path_factory):
    return Host(tmp_path_factory.mktemp("questions"))


@pytest.fixture
def untouched(_untouched):
    """A shared host for tests that end before anything is installed."""
    yield _untouched
    assert not (_untouched.repo / ".env").exists() and not (_untouched.repo / ".install-state").exists()
    assert not (_untouched.repo / ".env.tmp").exists() and not (_untouched.repo / "nginx/ssl").exists()


def _first(dialog, data, *, hostname="", certificate="", password="", libreoffice=""):
    """The questions of a first install; Enter where nothing is given."""
    dialog.answer(f"Public hostname [{HOST}]: ", hostname)
    dialog.answer("Certificate file (Enter = make one for testing): ", certificate)
    dialog.answer("Data directory [/srv/mindrouter]: ", str(data))
    dialog.answer("make one and show it at the end): ", password)
    if password:
        dialog.answer("The same password again: ", password)
    dialog.answer("Include LibreOffice? (yes/no) [yes]: ", libreoffice)
    dialog.expect("Please check. Nothing has been changed yet.")


GO = "Install now? (yes, no, or a number to change that line) [yes]: "


# --- a first install ---------------------------------------------------------------------

def test_enter_everywhere_installs(host):
    dialog = host.dialog()
    dialog.expect("Nothing is changed until you say yes")
    _first(dialog, host.data)
    for line in (f"1  Address         https://{HOST}", "2  Certificate     made by the installer, for testing",
                 f"3  Data            {host.data}", "4  Administrator   admin; the password is made now and shown at the end",
                 "5  LibreOffice     yes"):
        dialog.expect(line)
    dialog.answer(GO)
    assert dialog.end() == 0, dialog.out
    host.load()
    assert host.state["admin_password"] in dialog.out and len(host.state["admin_password"]) == 20
    assert host.env_values()["INSTALL_LIBREOFFICE"] == "true"
    assert host.state_values()["CERTIFICATE"] == "self-signed"


def test_the_host_is_checked_before_anything_is_asked(untouched):
    """No answer is lost to a host that is not ready."""
    dialog = untouched.dialog(env={"FAKE_SS": "LISTEN 0 511 0.0.0.0:443 0.0.0.0:*\n"})
    assert dialog.end() == 3
    assert "ports 80 or 443 are in use" in dialog.out and "Public hostname" not in dialog.out


def test_a_wrong_entry_is_explained_and_asked_again(untouched):
    dialog = untouched.dialog()
    dialog.answer("Public hostname [", "localhost")
    dialog.expect("'localhost' is not a usable public hostname")
    dialog.answer("Public hostname [", f"https://{HOST.upper()}/login")
    dialog.answer("Certificate file", "/nowhere/site.crt")
    dialog.expect("cannot read the certificate /nowhere/site.crt")
    dialog.answer("Certificate file")
    dialog.answer("Data directory [", "here")
    dialog.expect("absolute path")
    dialog.answer("Data directory [", str(untouched.data))
    dialog.answer("at the end): ", "short")
    dialog.expect("at least 12 characters")
    dialog.answer("at the end): ", "correct horse battery")
    dialog.answer("The same password again: ", "correct horse batterie")
    dialog.expect("The two passwords are not the same")
    dialog.answer("at the end): ", "correct horse battery")
    dialog.answer("The same password again: ", "correct horse battery")
    dialog.answer("LibreOffice? (yes/no) [yes]: ", "maybe")
    dialog.expect("Please type yes or no.")
    dialog.answer("LibreOffice? (yes/no) [yes]: ", "n")
    dialog.expect(f"1  Address         https://{HOST}\r\n")
    dialog.expect("admin, with your password")
    dialog.expect("5  LibreOffice     no")
    dialog.answer(GO, "no")
    assert dialog.end() == 4 and dialog.out.rstrip().endswith("Nothing was changed.")
    assert "correct horse" not in dialog.out and "short" not in dialog.out


@needs_names
def test_a_number_changes_one_line_of_the_summary(host):
    cert, key = make_cert(host, "other", cn=OTHER)
    dialog = host.dialog()
    _first(dialog, host.data)
    dialog.answer(GO, "6")
    dialog.expect("yes, no or a number from 1 to 5")
    dialog.answer(GO, "3")
    dialog.answer(f"Data directory [{host.data}]: ", str(host.tmp / "elsewhere"))
    dialog.expect(f"3  Data            {host.tmp}/elsewhere")
    dialog.answer(GO, "2")
    dialog.answer("Certificate file (Enter = make one for testing): ", str(cert))
    dialog.answer("Private key that belongs to it: ", str(key))
    dialog.expect(f"the certificate does not name {HOST}")
    dialog.answer(GO, "1")
    dialog.answer(f"Public hostname [{HOST}]: ", OTHER)
    dialog.expect(f"1  Address         https://{OTHER}")
    assert dialog.out.count("the certificate does not name") == 1  # it fits the new name
    dialog.expect(f"2  Certificate     {cert}")
    dialog.answer(GO, "5")
    dialog.answer("LibreOffice? (yes/no) [yes]: ", "no")
    dialog.answer(GO)
    assert dialog.end() == 5, dialog.out  # the stand-in answers only for the first name
    assert host.env_values()["APP_BASE_URL"] == f"https://{OTHER}"
    assert host.env_values()["INSTALL_LIBREOFFICE"] == "false"
    assert host.state_values()["DATA_DIR"] == f"{host.tmp}/elsewhere" and not host.data.exists()
    assert (host.repo / "nginx/ssl/fullchain.crt").read_bytes() == cert.read_bytes()


def test_answers_given_up_front_are_not_asked(untouched):
    untouched.write_answers(MR_INSTALL_DATA_DIR=None, MR_INSTALL_TLS_CERT="",
                            MR_INSTALL_ADMIN_PASSWORD="correct horse battery")
    dialog = untouched.dialog("--answers", str(untouched.answers))
    dialog.answer("Data directory [/srv/mindrouter]: ", str(untouched.data))
    dialog.answer(GO, "1")  # a given answer can be changed here all the same
    dialog.answer(f"Public hostname [{HOST}]: ", OTHER)
    dialog.expect(f"https://{OTHER}")
    dialog.answer(GO, "no")
    assert dialog.end() == 4
    for question in ("Certificate file", "Password (", "LibreOffice?"):
        assert question not in dialog.out


def test_nothing_is_asked_when_every_answer_was_given(host):
    host.state["fail"] = {"build": 1}
    host.save()
    host.write_answers(MR_INSTALL_TLS_CERT="", MR_INSTALL_ADMIN_PASSWORD="correct horse battery")
    dialog = host.dialog("--answers", str(host.answers))
    assert dialog.end() == 1 and "Building the app image" in dialog.out
    assert "Install now?" not in dialog.out


def test_a_server_without_a_full_name_is_offered_its_address(untouched):
    nameless = {"FAKE_HOSTNAME": "mrinstalltest", "FAKE_IP": "172.27.192.238"}
    dialog = untouched.dialog(env=nameless)
    dialog.expect("This server has no full name yet. Its address is enough for a test.")
    dialog.answer("Public hostname [172.27.192.238]: ")
    dialog.expect("Certificate file")
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    # Nobody chose it in a run without questions.
    untouched.write_answers(MR_INSTALL_HOSTNAME=None)
    result = untouched.run(env=nameless)
    assert result.returncode == 2 and "MR_INSTALL_HOSTNAME: 'mrinstalltest' is not a usable" in result.stderr


def test_the_end_of_input_stops(untouched):
    """Not: take the default for everything that is left."""
    dialog = untouched.dialog()
    dialog.answer("Public hostname [")
    dialog.expect("Certificate file")
    dialog.type(CTRL_D)
    assert dialog.end() == 130
    assert "Stopped. Nothing was changed, and your answers were not kept." in dialog.out


@pytest.mark.parametrize("key", [CTRL_C, CTRL_D])
def test_a_stop_at_the_password_gives_the_terminal_its_echo_back(untouched, key):
    untouched.write_answers()
    script = f'trap : INT; bash "{untouched.repo}/install.sh" --no-banner --answers "{untouched.answers}"; echo "status $?"; read -r x'
    dialog = untouched.dialog(argv=["bash", "-c", script])
    dialog.answer("Certificate file")
    dialog.expect("make one and show it at the end): ")
    assert not dialog.echo()  # off already when the prompt appears
    dialog.type(key)
    dialog.expect("status 130")
    assert dialog.echo()
    dialog.type("\n")
    dialog.end()


def test_keys_pressed_too_early_answer_nothing(untouched):
    dialog = untouched.dialog(env={"FAKE_SLOW_NETWORK": "1"})
    dialog.expect("Checking ports")
    dialog.type("too-early.mindrouter-test.edu\n\n\n")
    dialog.answer(f"Public hostname [{HOST}]: ")
    dialog.answer("Certificate file")
    dialog.answer("Data directory [", str(untouched.data))
    dialog.answer("at the end): ", "correct horse battery\nno\nno")  # pasted with more behind it
    dialog.answer("The same password again: ", "correct horse battery")
    dialog.answer("LibreOffice? (yes/no) [yes]: ")
    dialog.expect(f"https://{HOST}")
    dialog.expect("admin, with your password")
    dialog.expect(GO)
    dialog.type(CTRL_C)
    assert dialog.end() == 130


# --- certificates ------------------------------------------------------------------------

def test_a_key_with_a_passphrase_is_refused_with_the_way_out(untouched):
    """openssl must not ask for the passphrase in the middle of the questions."""
    cert, key = make_cert(untouched, "locked")
    locked = untouched.tmp / "locked-with-passphrase.key"
    openssl("pkey", "-in", key, "-aes256", "-passout", "pass:secret", "-out", locked)
    untouched.write_answers()
    dialog = untouched.dialog("--answers", str(untouched.answers))
    dialog.answer("Certificate file", "~/locked.crt")  # HOME is the folder of the test
    dialog.answer("Private key that belongs to it: ", str(locked))
    dialog.expect("has a passphrase")
    dialog.expect(f"openssl pkey -in {locked} -out NEW-FILE")
    dialog.answer("Private key that belongs to it: ", str(key))
    dialog.answer("at the end): ")
    dialog.expect(f"2  Certificate     {cert}")
    dialog.type(CTRL_C)
    assert dialog.end() == 130 and "pass phrase" not in dialog.out
    untouched.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(locked))
    result = untouched.run()
    assert result.returncode == 2 and "MR_INSTALL_TLS_KEY" in result.stderr and "has a passphrase" in result.stderr


def _put_pair(host, name, cn=HOST, issuer=None):
    cert, key = make_cert(host, name, cn=cn, issuer=issuer)
    ssl = host.repo / "nginx/ssl"
    ssl.mkdir(parents=True, exist_ok=True)
    shutil.copy(cert, ssl / "fullchain.crt")
    shutil.copy(key, ssl / "server.key")
    return cert.read_bytes(), key.read_bytes()


def _pair(folder):
    return (folder / "fullchain.crt").read_bytes(), (folder / "server.key").read_bytes()


def test_a_certificate_that_is_there_already_is_offered(host):
    pair = _put_pair(host, "theirs", issuer="a-real-authority")
    host.write_answers(MR_INSTALL_ADMIN_PASSWORD="correct horse battery")
    dialog = host.dialog("--answers", str(host.answers))
    dialog.answer("Certificate file [nginx/ssl/fullchain.crt, already here]: ")
    dialog.expect("2  Certificate     nginx/ssl/fullchain.crt, already here")
    dialog.answer(GO)
    dialog.end()
    assert _pair(host.repo / "nginx/ssl") == pair
    assert host.state_values()["CERTIFICATE"] == "provided"


@needs_names
def test_a_certificate_that_gets_replaced_is_kept_aside(host):
    """Without questions, too. What the installer made for another name is not
    worth keeping in place."""
    old = _put_pair(host, "old", cn="old-name.mindrouter-test.edu")
    result = host.install()
    saved = next((host.repo / ".install-backups").glob("*-install"))
    assert _pair(saved) == old and f"is now in {saved}" in result.stdout
    assert _pair(host.repo / "nginx/ssl") != old
    assert mode(host.repo / "nginx/ssl/server.key") == 0o600 and mode(saved) == 0o700


# --- stopped on the way ------------------------------------------------------------------

def test_a_stop_at_the_certificate_leaves_a_fresh_start(host):
    """.env comes after the certificate, and the state at once after .env."""
    fake = host.bin / "openssl"
    fake.write_text(f'#!/bin/bash\n[ "$1" != req ] || [ -e "{host.tmp}/once" ] || {{ touch "{host.tmp}/once"; exit 1; }}\n'
                    f'exec "{OPENSSL}" "$@"\n')
    assert host.run().returncode == 1
    assert not (host.repo / ".env").exists()
    assert "Carrying on" not in host.install().stdout


def test_ctrl_c_during_the_build_says_how_to_carry_on(host):
    host.state["slow"] = {"build app": [20]}
    host.save()
    dialog = host.dialog()
    _first(dialog, host.data)
    dialog.answer(GO)
    host.wait_until_slow("build app")
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    assert "Stopped. Start ./install.sh again: it carries on from here." in dialog.out
    assert "failed" not in dialog.out  # a stop is not an error
    assert host.state_values()["RESUME"] == "install"
    # The next run asks only for the password, which is stored nowhere.
    dialog = host.dialog()
    dialog.expect(f"Carrying on with the install that stopped before it finished ({HOST}).")
    dialog.answer("at the end): ")
    assert dialog.end() == 0, dialog.out
    assert "Public hostname" not in dialog.out and "Install now?" not in dialog.out
