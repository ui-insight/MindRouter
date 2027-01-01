"""install.sh at a terminal: what it asks, what it does with the answers, and
what a stop leaves behind.

The installer runs on a real pseudo-terminal, on the pretend host of
installer_host.py. To keep this fast, tests that change nothing share one host,
and tests of a running install share one installed host, put back before each.
"""

import os
import re
import shutil
import signal
import subprocess

import pytest

from backend.app.tests.unit.installer_host import (
    CLIENT, FACULTY, HOST, KNOWS_NAMES, OPENSSL, SECRET, STAFF, TENANT, VERSION, Host, copy_back, make_cert, mode,
    next_version, openssl, shell)

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("openssl") is None,
                                reason="needs git and openssl")

needs_user = pytest.mark.skipif(os.getuid() == 0, reason="root needs no sudo")
needs_names = pytest.mark.skipif(not KNOWS_NAMES, reason="this openssl cannot say which host a certificate names")
OTHER = "ai.mindrouter-test.edu"
CTRL_C, CTRL_D, LEFT = "\x03", "\x04", "\x1b[D"
STRAY_KEY = "That contains a key such as an arrow or Tab, which does not work here."


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


@pytest.fixture(scope="module")
def _untouched(tmp_path_factory):
    return Host(tmp_path_factory.mktemp("questions"))


@pytest.fixture
def untouched(_untouched):
    """A shared host for tests that end before anything is installed."""
    _untouched.load()
    _untouched.state["microsoft"] = ["ok"]
    _untouched.save()
    yield _untouched
    assert not (_untouched.repo / ".env").exists() and not (_untouched.repo / ".install-state").exists()
    assert not (_untouched.repo / ".env.tmp").exists() and not (_untouched.repo / "nginx/ssl").exists()


PROVIDER = "Which one? (1-4, Enter = none for now): "


def _first(dialog, data, *, hostname="", certificate="", password="", libreoffice="", provider="", then=()):
    """The questions of a first install; Enter where nothing is given. What follows
    the choice of a provider comes in "then": questions and answers."""
    dialog.answer(f"Public hostname [{HOST}]: ", hostname)
    dialog.answer("Certificate file (Enter = make one for testing): ", certificate)
    dialog.answer("Data directory [/srv/mindrouter]: ", str(data))
    dialog.answer("make one and show it at the end): ", password)
    if password:
        dialog.answer("The same password again: ", password)
    dialog.answer("Include LibreOffice? (yes/no) [yes]: ", libreoffice)
    dialog.answer(PROVIDER, provider)
    for question, text in then:
        dialog.answer(question, text)
    dialog.expect("Please check. Nothing has been changed yet.")


GO = "Install now? (yes, no, or a number to change that line) [yes]: "


# --- a first install ---------------------------------------------------------------------

def test_enter_everywhere_installs(host):
    dialog = host.dialog()
    dialog.expect("Nothing is changed until you say yes")
    _first(dialog, host.data)
    for line in (f"1  Address         https://{HOST}", "2  Certificate     made by the installer, for testing",
                 f"3  Data            {host.data}", "4  Administrator   admin; the password is made now and shown at the end",
                 "5  LibreOffice     yes", '6  Sign-in         "admin" with the password'):
        dialog.expect(line)
    dialog.answer(GO)
    assert dialog.end() == 0, dialog.out
    host.load()
    assert host.state["admin_password"] in dialog.out and len(host.state["admin_password"]) == 20
    assert host.env_values()["INSTALL_LIBREOFFICE"] == "true"
    assert host.state_values()["CERTIFICATE"] == "self-signed"
    assert dialog.out.count("\r\nWhat you do next:\r\n") == 1
    for step in (f"1  Sign in as admin: https://{HOST}/login", f"Add your first model server: https://{HOST}/admin/backends",
                 "For sign-in with your organization's accounts, start ./install.sh again and choose 2"):
        dialog.expect(step)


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
    dialog.answer("Data directory [", f"{untouched.data}x{LEFT}")
    dialog.expect(STRAY_KEY)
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
    dialog.answer(PROVIDER, "5")
    dialog.expect("Please type a number from 1 to 4.")
    dialog.answer(PROVIDER)
    dialog.expect(f"1  Address         https://{HOST}\r\n")
    dialog.expect("admin, with your password")
    dialog.expect("5  LibreOffice     no")
    for number in ("0", "01", "7", "9" * 25):
        dialog.answer(GO, number)
        dialog.expect("Please type yes, no or a number from 1 to 6.")
    dialog.answer(GO, "no")
    assert dialog.end() == 4 and dialog.out.rstrip().endswith("Nothing was changed.")
    assert "correct horse" not in dialog.out and "short" not in dialog.out
    assert "install.sh: line" not in dialog.out   # no complaint of Bash about the long number


@needs_names
def test_a_number_changes_one_line_of_the_summary(host):
    cert, key = make_cert(host, "other", cn=OTHER)
    dialog = host.dialog()
    _first(dialog, host.data)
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


@needs_user
def test_the_summary_says_that_sudo_may_ask_again(untouched):
    untouched.state["needs_sudo"] = True
    untouched.save()
    dialog = untouched.dialog()
    _first(dialog, untouched.data)
    dialog.expect("The installation takes a while. sudo may ask for your password again.")
    dialog.expect(GO)
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    untouched.state["needs_sudo"] = False
    untouched.save()


def test_answers_given_up_front_are_not_asked(untouched):
    untouched.write_answers(MR_INSTALL_DATA_DIR=None, MR_INSTALL_TLS_CERT="", MR_INSTALL_ADMIN_PASSWORD="correct horse battery",
                            MR_INSTALL_SSO="oidc", MR_INSTALL_OIDC_ISSUER=ISSUER, MR_INSTALL_OIDC_CLIENT_ID="my-app",
                            MR_INSTALL_OIDC_CLIENT_SECRET="abcd", MR_INSTALL_ADMIN_EMAIL="wrong@our-site.edu")
    dialog = untouched.dialog("--answers", str(untouched.answers))
    dialog.answer("Data directory [/srv/mindrouter]: ", str(untouched.data))
    dialog.expect("7  Your email      wrong@our-site.edu")
    for question in ("Certificate file", "Password (", "LibreOffice?", "Which one?", "Your email address"):
        assert question not in dialog.out
    dialog.answer(GO, "1")  # a given answer can be changed here all the same
    dialog.answer(f"Public hostname [{HOST}]: ", OTHER)
    dialog.expect(f"https://{OTHER}")
    dialog.answer(GO, "5")
    dialog.answer("LibreOffice? (yes/no) [no]: ", "yes")
    dialog.answer(GO, "7")  # OpenID Connect has no question for it, but a given address counts
    dialog.answer("Your email address (or the word none) [wrong@our-site.edu]: ", "me@our-site.edu")
    dialog.expect("7  Your email      me@our-site.edu")
    dialog.answer(GO, "no")
    assert dialog.end() == 4


def test_nothing_is_asked_when_every_answer_was_given(host):
    host.state["fail"] = {"build": 1}
    host.save()
    host.write_answers(MR_INSTALL_TLS_CERT="", MR_INSTALL_ADMIN_PASSWORD="correct horse battery", MR_INSTALL_SSO="none")
    dialog = host.dialog("--answers", str(host.answers))
    assert dialog.end() == 1 and "Building the app image" in dialog.out
    assert "Install now?" not in dialog.out


def test_a_server_without_a_full_name_is_offered_its_address(untouched):
    nameless = {"FAKE_HOSTNAME": "gateway", "FAKE_IP": "192.0.2.10"}
    dialog = untouched.dialog(env=nameless)
    dialog.expect("This server has no full name yet. Its address is enough for a test.")
    dialog.answer("Public hostname [192.0.2.10]: ")
    dialog.expect("Certificate file")
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    # Nobody chose it in a run without questions.
    untouched.write_answers(MR_INSTALL_HOSTNAME=None)
    result = untouched.run(env=nameless)
    assert result.returncode == 2 and "MR_INSTALL_HOSTNAME: 'gateway' is not a usable" in result.stderr


def test_the_end_of_input_stops(untouched):
    """Not: take the default for everything that is left."""
    dialog = untouched.dialog()
    dialog.answer("Public hostname [")
    dialog.expect("Certificate file")
    dialog.type(CTRL_D)
    assert dialog.end() == 130
    assert "Stopped. Nothing was changed, and your answers were not kept." in dialog.out


def test_a_closed_terminal_ends_the_questions(untouched):
    dialog = untouched.dialog()
    dialog.answer("Public hostname [")
    dialog.expect("Certificate file")
    assert dialog.hang_up() == 130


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
    dialog.answer(PROVIDER)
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
    untouched.write_answers(MR_INSTALL_SSO="none")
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
    host.write_answers(MR_INSTALL_ADMIN_PASSWORD="correct horse battery", MR_INSTALL_SSO="none")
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


# --- sign-in and groups ------------------------------------------------------------------

LATER = " (Enter = I do not have it yet): "
HIDDEN = " (hidden; Enter = I do not have it yet): "
KEEP = " (hidden; Enter = keep the present one): "
ASK_TENANT, ASK_CLIENT, ASK_SECRET = "Directory (tenant) ID", "Application (client) ID", 'Client secret, the "Value"'
ENTRA = ((ASK_TENANT + LATER, TENANT), (ASK_CLIENT + LATER, CLIENT), (ASK_SECRET + HIDDEN, SECRET))
EMAIL = "Your email address (Enter = nobody for now): "
NOBODY = "Your own email address at your organization."
WHO = "Who decides? (1-3) [1]: "
ISSUER = "https://sign-in.other-site.edu"
METADATA = "https://idp.other-site.edu/metadata"


def _rule(number):
    return f"Rule {number}: Object ID of the Entra group (Enter = no {'rules yet' if number == 1 else 'more rules'}): "


RULES = ((WHO, "2"), (_rule(1), FACULTY), ("Which MindRouter group? (1-6): ", "3"),
         (_rule(2), STAFF), ("Which MindRouter group? (1-6): ", "staff"), (_rule(3), ""))


def test_entra_with_rules_from_the_first_question_to_the_end(host):
    dialog = host.dialog()
    _first(dialog, host.data, provider="1", then=(*ENTRA, (EMAIL, "Me@Our-Site.edu"), *RULES))
    for line in ('6  Sign-in         Microsoft Entra, and "admin" with the password',
                 '7  Your email      me@our-site.edu gets the account "admin"',
                 "8  Groups          Entra rules, with exceptions",
                 f"     rule 1        Entra group {FACULTY}: Faculty", f"     rule 2        Entra group {STAFF}: Staff"):
        dialog.expect(line)
    dialog.answer(GO)
    assert dialog.end() == 0, dialog.out
    host.load()
    env = host.env_values()
    assert (env["AZURE_AD_TENANT_ID"], env["AZURE_AD_CLIENT_ID"]) == (TENANT, CLIENT)
    assert env["AZURE_AD_CLIENT_SECRET"] == f"'{SECRET}'"
    assert host.state["groups"]["rules"] == [f"{FACULTY}=faculty", f"{STAFF}=staff"]
    assert any("--email me@our-site.edu" in c for c in host.compose_calls())
    dialog.expect("is running at")
    for line in ("Groups:         Entra rules, with exceptions (2 rules)", "1  Make sure that this address is registered at Microsoft Entra",
                 f"2  Try the sign-in, in a private window: https://{HOST}/login", "3  After some sign-ins, see whether the rules fit"):
        dialog.expect(line)
    assert "To be administrator yourself" not in dialog.out
    everywhere = dialog.out + host.log_file.read_text() + host.state_file.read_text().replace(SECRET, "")
    everywhere += "".join((host.repo / name).read_text() for name in (".install.log", ".install-state"))
    assert "not-a-comment" not in everywhere


def test_only_the_value_that_microsoft_refuses_is_asked_again(untouched):
    untouched.state["microsoft"] = ["90002", "700016", "7000215", "7000222", "ok"]
    untouched.save()
    dialog = untouched.dialog()
    for question, text in (("Public hostname [", ""), ("Certificate file", ""), ("Data directory", str(untouched.data)),
                           ("at the end): ", ""), ("LibreOffice?", ""), (PROVIDER, "1")):
        dialog.answer(question, text)
    dialog.expect(f"       https://{HOST}/login/azure/authorized\r\n")
    for text, said in (("common", "people from everywhere"), ("our-site.edu", "That is not an ID")):
        dialog.answer(ASK_TENANT + LATER, text)
        dialog.expect(said)
    dialog.answer(ASK_TENANT + LATER, TENANT)
    dialog.answer(ASK_CLIENT + LATER, TENANT)
    dialog.expect("That is the directory (tenant) ID.")
    dialog.answer(ASK_CLIENT + LATER, CLIENT)
    dialog.expect(ASK_SECRET + HIDDEN)
    assert not dialog.echo()  # off already when the prompt appears
    dialog.type(CLIENT + "\n")
    dialog.expect('That is the "Secret ID". Copy the column "Value" next to it.')
    dialog.answer(ASK_SECRET + HIDDEN, f"{SECRET}\t{CLIENT}")   # both columns
    dialog.expect(STRAY_KEY)
    dialog.answer(ASK_SECRET + HIDDEN, f"  {SECRET} \r")
    dialog.expect(f"ok  {len(SECRET)} characters")
    start = len(dialog.out)
    dialog.expect("(AADSTS90002)")
    dialog.answer(ASK_TENANT + LATER, TENANT.upper())
    dialog.expect("(AADSTS700016)")
    dialog.answer(ASK_CLIENT + LATER, CLIENT)
    dialog.expect('Copy the column "Value", not "Secret ID". (AADSTS7000215)')
    dialog.answer(ASK_SECRET + HIDDEN, "another-one")
    dialog.expect("(AADSTS7000222)")
    dialog.answer(ASK_SECRET + HIDDEN, "the-right-one")
    dialog.expect("Asking Microsoft... ok: the tenant, the app and the secret are right")
    asked = re.findall(r"(Directory|Application|Client secret).*?: ", dialog.out[start:])
    assert asked == ["Directory", "Application", "Client secret", "Client secret"]
    dialog.answer(EMAIL)
    dialog.answer(WHO, "2")
    for text, said in ((CLIENT, "the application (client) ID"), ("Faculty", "That is not an ID")):
        dialog.answer(_rule(1), text)
        dialog.expect(said)
    dialog.answer(_rule(1), FACULTY)
    dialog.expect("These people get:  1 Students  2 Staff  3 Faculty  4 Researchers  5 Nerds\r\n      6 Other\r\n")
    for text in ("", "7"):
        dialog.answer("Which MindRouter group? (1-6): ", text)
        dialog.expect("Please type a number from 1 to 6.")
    dialog.answer("Which MindRouter group? (1-6): ", "1")
    dialog.answer(_rule(2), FACULTY)
    dialog.expect("There is a rule for this Entra group already.")
    dialog.answer(_rule(2))
    dialog.expect('7  Your email      not given: nobody gets the account "admin" by signing in')
    dialog.expect(f"rule 1        Entra group {FACULTY}: Students")
    # Enter at the first rule: a choice without a rule cannot be saved.
    dialog.answer(GO, "8")
    dialog.answer("Who decides? (1-3) [2]: ")
    dialog.answer(_rule(1))
    dialog.expect("no rules yet, so MindRouter decides for now. Add rules and switch over here:")
    dialog.expect(f"https://{HOST}/admin/group-rules")
    dialog.expect("8  Groups          MindRouter decides\r\n")
    dialog.expect(GO)
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    for secret in ("not-a-comment", "another-one", "the-right-one"):
        assert secret not in dialog.out


def test_a_provider_can_be_changed_or_dropped_in_the_summary(untouched):
    untouched.state["microsoft"] = ["silent"]
    untouched.save()
    dialog = untouched.dialog()
    _first(dialog, untouched.data, provider="1", then=(*ENTRA, (EMAIL, "me@our-site.edu"), *RULES))
    assert "cannot reach login.microsoftonline.com" in dialog.out   # a warning; the values are kept
    # The same provider again: what was entered stands in brackets.
    dialog.answer(GO, "6")
    dialog.answer("Which one? (1-4, or the word none) [entra]: ")
    dialog.answer(f"{ASK_TENANT} [{TENANT}]: ")
    dialog.answer(f"{ASK_CLIENT} [{CLIENT}]: ", TENANT[:-1] + "6")
    dialog.answer(ASK_SECRET + KEEP)
    dialog.expect("7  Your email      me@our-site.edu")
    dialog.expect("rule 2")
    dialog.answer(GO, "7")
    dialog.answer("Your email address (or the word none) [me@our-site.edu]: ", "none")
    dialog.expect("7  Your email      not given")
    # A new name for the host is a new address to register.
    dialog.answer(GO, "1")
    dialog.answer(f"Public hostname [{HOST}]: ", OTHER)
    dialog.expect(f"must be registered at Microsoft Entra: https://{OTHER}/login/azure/authorized")
    dialog.answer(GO, "6")
    dialog.answer("Which one? (1-4, or the word none) [entra]: ", "none")
    dialog.expect('6  Sign-in         "admin" with the password\r\n')
    dialog.answer(GO, "7")
    dialog.expect("a number from 1 to 6")  # no email and no groups without a provider
    dialog.expect(GO)
    dialog.type(CTRL_C)
    assert dialog.end() == 130


def test_what_is_not_at_hand_is_left_for_later(untouched):
    """Enter at any value of any provider: nothing of it is kept."""
    untouched.state["pages"] = {ISSUER + "/.well-known/openid-configuration": '{"authorization_endpoint":"%s/auth"}' % ISSUER}
    untouched.save()
    dialog = untouched.dialog()
    _first(dialog, untouched.data, provider="1", then=((ASK_TENANT + LATER, ""),))
    google, oidc = ("Client ID" + LATER, "1-x.apps.googleusercontent.com"), ("Issuer address, https://..." + LATER, ISSUER)
    for number, name, values in (("1", "Microsoft Entra", [*ENTRA[:1], (ASK_CLIENT + LATER, "")]),
                                 ("1", "Microsoft Entra", [*ENTRA[:2], (ASK_SECRET + HIDDEN, "")]),
                                 ("2", "Google Workspace", [("Client ID" + LATER, "")]),
                                 ("2", "Google Workspace", [google, ("Client secret" + HIDDEN, "")]),
                                 ("3", "OpenID Connect", [(oidc[0], "")]),
                                 ("3", "OpenID Connect", [oidc, ("Client ID" + LATER, "")]),
                                 ("3", "OpenID Connect", [oidc, ("Client ID" + LATER, "my-app"), ("Client secret" + HIDDEN, "")]),
                                 ("4", "SAML 2.0", [("Metadata address of your identity provider, https://..." + LATER, "")])):
        dialog.answer(GO, "6")
        dialog.answer(PROVIDER, number)
        for question, text in values:
            dialog.answer(question, text)   # never in brackets: the tries before left nothing
        dialog.expect(f"{name} is left for later.")
        dialog.expect(f'6  Sign-in         "admin" with the password ({name} later)')
    dialog.expect(GO)
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    assert NOBODY not in dialog.out


def test_later_is_remembered_at_the_end(host):
    dialog = host.dialog()
    _first(dialog, host.data, provider="1", then=((ASK_TENANT + LATER, ""),))
    dialog.answer(GO)
    assert dialog.end() == 0, dialog.out
    assert (f"For sign-in with Microsoft Entra, register this address there, then start\r\n     ./install.sh again and "
            f"choose 2: https://{HOST}/login/azure/authorized") in dialog.out
    assert host.env_values()["AZURE_AD_CLIENT_ID"] == ""


def test_the_other_providers_and_who_gets_the_account_admin(untouched):
    """The email is asked only where the provider answers for its addresses."""
    untouched.state["pages"] = {
        "https://idp.other-site.edu/wrong": "<html/>",
        METADATA: '<EntityDescriptor entityID="x"><IDPSSODescriptor/></EntityDescriptor>',
        ISSUER + "/.well-known/openid-configuration": '{"authorization_endpoint":"%s/auth"}' % ISSUER}
    untouched.save()
    dialog = untouched.dialog()
    domain = 'Domain, such as your-site.edu (or the word "anyone")'
    _first(dialog, untouched.data, provider="2", then=(
        ("Client ID" + LATER, "my-app"), ("ends in .apps.googleusercontent.com", ""), ("Client ID" + LATER, ""),))
    dialog.answer(GO, "6")
    dialog.answer(PROVIDER, "google")
    dialog.expect(f"       https://{HOST}/login/google/authorized\r\n")
    dialog.answer("Client ID" + LATER, "1-x.apps.googleusercontent.com")
    dialog.answer("Client secret" + HIDDEN, "GOCSPX-****")
    dialog.expect("Google shows only a part of this secret")
    dialog.answer("Client secret" + HIDDEN, "GOCSPX-abcd")
    dialog.answer(domain + ": ")
    dialog.expect('or the word "anyone".')
    dialog.answer(domain + ": ", "anyone")
    dialog.expect("noted; the first sign-in shows whether the secret is right")
    dialog.expect('6  Sign-in         Google Workspace, and "admin" with the password\r\n\r\n')   # no line 7
    dialog.answer(GO, "6")
    dialog.answer("[google]: ")
    dialog.answer("Client ID [1-x.apps.googleusercontent.com]: ")
    dialog.answer("Client secret" + KEEP)
    dialog.answer(domain + " [anyone]: ", "our-site.edu")
    dialog.answer(EMAIL, "me@our-site.edu")   # with a domain it is asked
    dialog.expect("7  Your email      me@our-site.edu")
    dialog.answer(GO, "6")
    for question, text in (("[google]: ", ""), ("Client ID [", ""), ("Client secret" + KEEP, ""),
                           (domain + " [our-site.edu]: ", "anyone")):
        dialog.answer(question, text)
    dialog.expect('6  Sign-in         Google Workspace, and "admin" with the password\r\n\r\n')   # and line 7 goes again
    dialog.answer(GO, "1")
    dialog.answer("Public hostname [", "10.1.2.3")
    dialog.expect("Google does not accept an IP address, so this sign-in is left out.")
    dialog.answer(GO, "6")
    dialog.answer(PROVIDER, "2")
    dialog.expect("Google does not accept an IP address. Give this host a name first.")
    dialog.answer(PROVIDER, "3")
    dialog.expect("Callback address:  https://10.1.2.3/login/oidc/authorized")
    dialog.answer("Issuer address, https://..." + LATER, "sign-in.other-site.edu")
    dialog.expect("must start with https://")
    dialog.answer("Issuer address, https://..." + LATER, ISSUER)
    dialog.answer("Client ID" + LATER, "my-app")
    dialog.answer("Client secret" + HIDDEN, "abcd")
    dialog.expect('6  Sign-in         OpenID Connect, and "admin" with the password\r\n\r\n')
    dialog.answer(GO, "6")
    dialog.answer("[oidc]: ", "4")
    dialog.expect("Entity ID:    https://10.1.2.3/saml/metadata")
    dialog.answer("Metadata address of your identity provider, https://..." + LATER, "https://idp.other-site.edu/wrong")
    dialog.expect("There is no metadata")
    dialog.answer("Metadata address of your identity provider, https://..." + LATER, METADATA)
    dialog.answer(EMAIL, "me")
    dialog.expect("That is not an email address.")
    dialog.answer(EMAIL, "me@our-site.edu")
    dialog.expect("7  Your email      me@our-site.edu")
    dialog.answer(GO, "1")
    dialog.answer("Public hostname [", OTHER)
    dialog.expect(f"registered at SAML 2.0: https://{OTHER}/login/saml/acs (entity ID https://{OTHER}/saml/metadata)")
    dialog.expect(GO)
    dialog.type(CTRL_C)
    assert dialog.end() == 130


# --- stopped on the way ------------------------------------------------------------------

def test_a_stop_before_env_leaves_a_fresh_start(host):
    """.env comes after the data directories and the certificate, and the state at once after .env."""
    host.write_answers(MR_INSTALL_DATA_DIR=f"{host.answers}/below-a-file")
    stopped = host.run().stderr
    assert "Creating the data directories" in stopped and "Nothing is installed yet, and your answers were not kept." in stopped
    assert not (host.repo / ".env").exists() and not (host.repo / ".install-state").exists()
    host.write_answers()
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


# --- a running install: --reconfigure ------------------------------------------------------

RESTART = ["up -d --no-deps app", "restart nginx"]   # the databases keep running
SIGN_IN = {"AZURE_AD_CLIENT_ID": "1", "AZURE_AD_TENANT_ID": "2",
           "GOOGLE_SSO_CLIENT_ID": "3", "GOOGLE_SSO_CLIENT_SECRET": "4",
           "GOOGLE_SSO_REDIRECT_URI": f"https://{HOST}/login/google/authorized",
           "OIDC_SSO_REDIRECT_URI": "https://sign-in.other-site.edu/oidc",
           "SAML_SP_ENTITY_ID": f"https://{HOST}/saml/metadata", "SAML_IDP_METADATA_URL": "https://idp.other-site.edu/m",
           "CORS_ORIGINS": f'["https://app.other-site.edu","https://{HOST}"]'}


@pytest.fixture(scope="module")
def _installed(tmp_path_factory):
    host = Host(tmp_path_factory.mktemp("running"))
    host.install()
    return host, copy_back(tmp_path_factory, host)


@pytest.fixture
def running(_installed):
    """A host with a running install, shared and put back after each test."""
    host, back = _installed
    back()
    return host


def _settings(host):
    """All that a change may touch, and that an undo must bring back."""
    host.load()
    files = [(host.repo / name).read_bytes() for name in (".env", ".install-state")]
    app = host.state["containers"]["app"]
    return files, _pair(host.repo / "nginx/ssl"), host.state["image_ids"]["mindrouter-app"], app["image_id"], app["env"]


def _set_env(host, **values):
    shell(host, "; ".join(f"env_set \"$ENV_FILE\" {key} '{value}'" for key, value in values.items()))


def _reconfigure(host, hostname="", libreoffice=""):
    dialog = host.dialog("--reconfigure", env={"FAKE_HOST": f"{HOST} {OTHER}", "MR_INSTALL_WAIT_SECONDS": "5"})
    dialog.answer(f"Public hostname [{HOST}]: ", hostname)
    dialog.answer("Certificate file")
    dialog.answer("Include LibreOffice? (yes/no) [no]: ", libreoffice)
    return dialog


@needs_names
def test_a_new_hostname_moves_every_address_that_had_the_old_one(running):
    _set_env(running, **SIGN_IN)
    old = _pair(running.repo / "nginx/ssl")
    dialog = _reconfigure(running, OTHER)
    assert dialog.end() == 0, dialog.out
    env = running.env_values()
    assert env["APP_BASE_URL"] == f"https://{OTHER}"
    assert env["AZURE_AD_REDIRECT_URI"] == f"https://{OTHER}/login/azure/authorized"
    assert env["GOOGLE_SSO_REDIRECT_URI"] == f"https://{OTHER}/login/google/authorized"
    assert env["OIDC_SSO_REDIRECT_URI"] == "https://sign-in.other-site.edu/oidc"  # never was on the old name
    assert env["SAML_SP_ENTITY_ID"] == f"https://{HOST}/saml/metadata"  # a name, not an address
    assert env["CORS_ORIGINS"] == f'["https://app.other-site.edu","https://{OTHER}"]'
    after = dialog.out.split("until the new address is registered there:")[1]
    assert re.findall(r"  (.*): (https://\S+)", after) == [
        ("Microsoft Entra", f"https://{OTHER}/login/azure/authorized"),
        ("Google Workspace", f"https://{OTHER}/login/google/authorized"), ("SAML 2.0", f"https://{OTHER}/login/saml/acs")]
    assert f"the entity ID stays https://{HOST}/saml/metadata" in after
    # The self-signed certificate named the old host; it is kept aside.
    saved = next((running.repo / ".install-backups").glob("*-reconfigure"))
    assert _pair(saved) == old and _pair(running.repo / "nginx/ssl") != old
    assert [c for c in running.compose_calls() if c.startswith(("up", "restart", "build"))] == RESTART
    state = running.state_values()
    assert state["HOSTNAME"] == OTHER and state["LAST_RUN"] == "reconfigure" and "UNDO_DIR" not in state


def test_a_certificate_from_the_operator_stays_when_the_name_changes(running):
    pair = _put_pair(running, "theirs", issuer="a-real-authority")
    shell(running, "state_set CERTIFICATE provided")
    running.write_answers(MR_INSTALL_HOSTNAME=OTHER)
    result = running.run("--reconfigure", env={"FAKE_HOST": f"{HOST} {OTHER}"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pair(running.repo / "nginx/ssl") == pair and running.state_values()["CERTIFICATE"] == "provided"
    assert not KNOWS_NAMES or f"the certificate does not name {OTHER}" in result.stdout


def test_enter_everywhere_keeps_every_setting(running):
    files, pair, *_ = _settings(running)
    dialog = _reconfigure(running)
    assert dialog.end() == 0, dialog.out
    after = _settings(running)
    assert after[0][0] == files[0] and after[1] == pair
    assert "certificate installed" not in dialog.out and "Nobody can sign in" not in dialog.out


@pytest.mark.parametrize("trouble,said", [
    ({"fail": {"build": 1}}, "Building the app image"),
    ({"fail": {"check": 1}}, "MindRouter cannot run with these settings"),
    ({"fail": {"up -d --no-deps app": 1}}, "Restarting MindRouter failed"),
    ({"health": {"app": ["unhealthy"]}}, "app did not become healthy"),
    ({"fail": {"restart nginx": 1}}, "Restarting nginx failed"),
    ({}, f"https://{OTHER}/healthz does not answer"),   # the stand-in for curl knows only the old name
])
def test_a_change_that_fails_leaves_everything_as_it_was(running, trouble, said):
    _set_env(running, **SIGN_IN)
    running.install("--reconfigure")  # so that the app has these settings
    before = _settings(running)
    running.state.update(trouble)
    running.save()
    running.log_file.unlink()
    running.write_answers(MR_INSTALL_HOSTNAME=OTHER, MR_INSTALL_LIBREOFFICE="yes")
    result = running.run("--reconfigure", env={"MR_INSTALL_WAIT_SECONDS": "1"})
    assert result.returncode == 1 and said in result.stderr, result.stdout + result.stderr
    assert _settings(running) == before
    restarts = [c for c in running.compose_calls() if c.startswith(("up", "restart"))]
    if "Building" in said:
        assert restarts == [] and "MindRouter runs on as before." in result.stdout  # nothing was written yet
    else:
        # Only what was restarted is restarted again: .env may hold edits that the app does not have yet.
        assert restarts[-2:] == ([] if "check" in trouble.get("fail", {}) else RESTART)
        assert "Putting the previous settings back... done" in result.stdout
    assert "mindrouter-app:undo" not in running.state["images"]
    assert not (running.repo / ".env.tmp").exists()


@needs_user
def test_a_failed_change_is_undone_through_sudo_as_well(running):
    before = _settings(running)
    running.state.update(needs_sudo=True, fail={"restart nginx": 1})
    running.save()
    running.write_answers(MR_INSTALL_LIBREOFFICE="yes")
    result = running.run("--reconfigure")
    assert result.returncode == 1 and "Putting the previous settings back... done" in result.stdout
    assert _settings(running) == before


def test_ctrl_c_during_the_build_of_a_change_touches_nothing(running):
    """The image is built before anything else is written."""
    before = _settings(running)
    running.state["slow"] = {"build": [20]}
    running.save()
    dialog = _reconfigure(running, OTHER, "yes")
    dialog.expect("Building the app image")
    running.wait_until_slow("build")
    dialog.type(CTRL_C)
    assert dialog.end() == 130
    assert "Stopped. Nothing was changed." in dialog.out and _settings(running) == before
    assert not [c for c in running.compose_calls() if c.startswith(("up", "restart"))]
    assert "mindrouter-app:undo" not in running.state["images"]


def test_ctrl_c_during_the_restart_puts_everything_back(running):
    """A second Ctrl-C does not reach the docker that is putting it back."""
    (running.repo / ".env.backup").write_text("the operator's own copy")
    before = _settings(running)
    running.state["slow"] = {"up -d --no-deps app": [20], "restart nginx": [1]}
    running.save()
    dialog = _reconfigure(running, OTHER)
    dialog.expect("Restarting MindRouter... ")
    running.wait_until_slow("up -d --no-deps app")
    assert running.env_values()["APP_BASE_URL"] == f"https://{OTHER}"
    dialog.type(CTRL_C)
    dialog.expect("Putting the previous settings back... ")
    running.wait_until_slow("restart nginx")
    dialog.type(CTRL_C)
    assert dialog.end() == 130, dialog.out
    assert re.search(r"Stopped\.\r\nPutting the previous settings back\.\.\. (\^C)?done", dialog.out), dialog.out
    assert _settings(running) == before
    assert [" ".join(c["argv"][5:]) for c in running.calls() if c.get("interrupted")] == ["up -d --no-deps app"]
    assert (running.repo / ".env.backup").read_text() == "the operator's own copy"


def test_a_closed_terminal_puts_everything_back(running):
    before = _settings(running)
    running.state["slow"] = {"up -d --no-deps app": [20]}
    running.save()
    dialog = _reconfigure(running, OTHER)
    dialog.expect("Restarting MindRouter... ")
    running.wait_until_slow("up -d --no-deps app")
    dialog.hang_up()
    assert _settings(running) == before
    assert running.compose_calls()[-2:] == RESTART


def test_a_closed_pipe_puts_everything_back(running):
    """Nobody reads the output any more, as after Ctrl-C with "| tee", or when ssh breaks. Without a trap for
    that, Bash 5.2 and later end without the EXIT trap."""
    before = _settings(running)
    running.state["slow"] = {"up -d --no-deps app": [2]}
    running.save()
    running.write_answers(MR_INSTALL_HOSTNAME=OTHER)
    argv = ["bash", running.repo / "install.sh", "--reconfigure", "--non-interactive", "--answers", running.answers]
    with subprocess.Popen(argv, cwd=running.repo, env=running.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        running.wait_until_slow("up -d --no-deps app")
        process.stdout.close()
    assert _settings(running) == before and running.compose_calls()[-2:] == RESTART
    assert process.returncode == 130


@pytest.mark.parametrize("step", ["run --rm --no-deps -T app python -m backend.app.bootstrap check", "up -d --no-deps app"])
def test_a_killed_change_is_undone_by_the_next_run(running, step):
    before = _settings(running)
    running.state["slow"] = {step: [20]}
    running.save()
    dialog = _reconfigure(running, OTHER, "yes")
    running.wait_until_slow(step)
    # Another run does not disturb this one while it works.
    running.write_answers()
    result = running.run()
    assert result.returncode == 4 and "another ./install.sh runs here at this moment" in result.stderr
    os.killpg(dialog.process.pid, signal.SIGKILL)
    dialog.end()
    assert running.env_values()["APP_BASE_URL"] == f"https://{OTHER}" and "UNDO_DIR" in running.state_values()
    assert "a change of settings did not finish" in running.run("--status").stdout
    result = running.install()
    kept = next((running.repo / ".install-backups").glob("*/env.replaced"))
    assert ("The last change of settings stopped before it finished.\n"
            f"What is in .env now is kept as {kept}\nPutting the previous settings back... done") in result.stdout
    assert f"APP_BASE_URL=https://{OTHER}" in kept.read_text()
    assert "No release newer than" in result.stdout  # and then it goes on
    assert _settings(running) == before
    # Always restarted, since the host may have started again in between.
    assert [c for c in running.compose_calls() if c.startswith(("up", "restart"))][-2:] == RESTART


def test_an_undo_that_cannot_finish_is_tried_again(running):
    before = _settings(running)
    running.state["fail"] = {"up -d --no-deps app": 2}
    running.save()
    running.write_answers(MR_INSTALL_HOSTNAME=OTHER)
    result = running.run("--reconfigure")
    assert result.returncode == 1 and "The next ./install.sh tries it again." in result.stdout
    assert running.env_values()["APP_BASE_URL"] == f"https://{HOST}"  # the files are back all the same
    _set_env(running, LOG_LEVEL="DEBUG")   # and what is written into .env now stays
    before[0][0] = before[0][0].replace(b"\nLOG_LEVEL=INFO\n", b"\nLOG_LEVEL=DEBUG\n")
    before[-1]["LOG_LEVEL"] = "DEBUG"
    running.write_answers()
    assert "Putting the previous settings back... done" in running.install().stdout
    assert _settings(running) == before


def test_a_linked_key_that_only_root_can_read_is_kept_and_put_back(running):
    ssl = running.repo / "nginx/ssl"
    pair = _pair(ssl)
    for name in ("fullchain.crt", "server.key"):
        (ssl / name).rename(ssl / f"2026-{name}")
        (ssl / name).symlink_to(f"2026-{name}")
    key = ssl / "server.key"
    key.chmod(0)
    assert running.run("--reconfigure").returncode == 0
    cert, new_key = make_cert(running, "new")
    running.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(new_key))
    running.state["fail"] = {"restart nginx": 1}
    running.save()
    result = running.run("--reconfigure")
    assert result.returncode == 1 and "previous settings back... done" in result.stdout
    assert mode(key) == 0
    key.chmod(0o600)
    assert _pair(ssl) == pair


def test_a_stopped_stack_is_started_before_it_is_changed(running):
    """Only the app restarts for a change, and it needs its databases."""
    running.state["containers"]["mariadb"]["health"] = "exited"
    running.save()
    assert running.run("--reconfigure").returncode == 0
    calls = [c for c in running.compose_calls() if c.startswith(("up", "restart"))]
    assert calls == ["up -d --no-recreate", *RESTART]


# --- a running install: the menu and the sign-in step ------------------------------------------

CHOICE = "Your choice (1-4) [1]: "
GROUPS_CALL = "run --rm --no-deps -T app python -m backend.app.bootstrap groups "


def _changes(host):
    return [c for c in host.compose_calls() if c.startswith(("up", "restart", "build", "stop"))]


def test_the_menu_checks_an_install_that_is_up_to_date(running):
    dialog = running.dialog()
    dialog.expect(f"MindRouter {VERSION} is installed here: https://{HOST}")
    dialog.expect("Looking for a newer release... none")
    dialog.expect("1  Check that everything works")
    dialog.expect("2  Sign-in and groups (now: local accounts only)")
    dialog.answer(CHOICE, "5")
    dialog.expect("Please type a number from 1 to 4.")
    dialog.answer(CHOICE)
    assert dialog.end() == 0, dialog.out
    assert "the app runs version" in dialog.out and _changes(running) == []


def test_enter_in_the_menu_upgrades(running):
    new = next_version(VERSION)
    running.release(new)
    dialog = running.dialog()
    dialog.expect(f"Looking for a newer release... {new}")
    dialog.expect(f"1  Upgrade to {new} (both databases are backed up first")
    dialog.answer(CHOICE)
    assert dialog.end() == 0, dialog.out
    assert running.state_values()["INSTALLED_VERSION"] == new
    assert dialog.out.count(CHOICE) == 1  # the new release's installer shows no menu


def test_changed_files_and_no_network_stop_only_the_upgrade(running):
    (running.repo / "docker-compose.prod.yml").open("a").write("# local edit\n")
    shutil.move(running.origin, str(running.origin) + ".away")
    dialog = running.dialog()
    dialog.expect("Looking for a newer release... could not look")
    dialog.expect("1  Check that everything works")
    dialog.answer(CHOICE)
    assert dialog.end() == 0, dialog.out
    shutil.move(str(running.origin) + ".away", running.origin)
    running.release(next_version(VERSION))
    dialog = running.dialog()
    dialog.answer(CHOICE, "4")
    dialog.expect(f"MindRouter at https://{HOST}")
    dialog.expect("Sign-in:      local accounts")
    assert dialog.end() == 0
    dialog = running.dialog()
    dialog.answer(CHOICE, "1")
    assert dialog.end() == 4 and "an upgrade would overwrite them" in dialog.out


def test_with_an_option_there_is_no_menu(running):
    """A script at a terminal keeps what it had: --yes upgrades, or says that there is nothing newer."""
    dialog = running.dialog("--yes")
    assert dialog.end() == 0 and "No release newer than" in dialog.out, dialog.out
    assert "Your choice" not in dialog.out


def test_the_menu_leads_to_the_other_settings(running):
    """It offers the name that MindRouter uses. In .install-state is another one after a change that
    failed in an older installer."""
    _set_env(running, APP_BASE_URL=f"https://{OTHER}")
    dialog = running.dialog()
    dialog.answer(CHOICE, "3")
    dialog.expect(f"Public hostname [{OTHER}]: ")
    dialog.type(CTRL_C)
    assert dialog.end() == 130 and "Stopped. Nothing was changed." in dialog.out


def test_entra_is_switched_on_from_the_menu(running):
    """An address left over from the example is corrected; only the app and nginx restart."""
    _set_env(running, AZURE_AD_REDIRECT_URI="https://mindrouter.example.edu/login/azure/authorized",
             AZURE_AD_DEFAULT_GROUP="researchers")
    (running.repo / ".env").chmod(0o400)   # mv would ask about that
    dialog = running.dialog()
    dialog.answer(CHOICE, "2")
    for number, name in enumerate(("Microsoft Entra", "Google Workspace", "OpenID Connect", "SAML 2.0"), start=1):
        dialog.expect(f"  {number}  {name:<19}off")
    dialog.answer("Set up or change which one? (1-4, Enter = nothing): ", "1")
    dialog.expect(f"       https://{HOST}/login/azure/authorized\r\n")
    for question, text in (*ENTRA, *RULES):
        dialog.answer(question, text)
    for line in ("Sign-in         Microsoft Entra: switched on", "Groups          Entra rules, with exceptions",
                 f"rule 2        Entra group {STAFF}: Staff", "MindRouter restarts for this."):
        dialog.expect(line)
    dialog.answer("Save and restart now? (yes/no) [yes]: ")
    assert dialog.end() == 0, dialog.out
    assert NOBODY not in dialog.out   # there is an administrator already
    assert "all others into Researchers." in dialog.out and "Entra groups gets Researchers." in dialog.out
    env = running.env_values()
    assert env["AZURE_AD_CLIENT_SECRET"] == f"'{SECRET}'"
    assert env["AZURE_AD_REDIRECT_URI"] == f"https://{HOST}/login/azure/authorized"
    assert _changes(running) == RESTART
    # The rules come last: the app refuses them until it runs with the new settings.
    assert running.compose_calls().index("restart nginx") < running.index(GROUPS_CALL + "--decided-by both")
    assert dialog.out.split("Sign-in with Microsoft Entra is on.")[1].count("To be administrator yourself") == 1
    assert running.state_values()["LAST_RUN"] == "sso" and "not-a-comment" not in dialog.out


def _with_entra(host, **groups):
    _set_env(host, AZURE_AD_TENANT_ID=TENANT, AZURE_AD_CLIENT_ID=CLIENT, AZURE_AD_CLIENT_SECRET="old~one")
    host.load()
    host.state["groups"] = groups
    host.save()


SSO = "Set up or change which one? (1-5, Enter = nothing): "


def test_a_new_secret_keeps_everything_else(running):
    _with_entra(running)
    dialog = running.dialog("--sso")
    dialog.expect("  1  Microsoft Entra    on")
    dialog.expect("  5  Groups             MindRouter decides")
    dialog.answer(SSO, "1")
    dialog.expect("For a new secret: Certificates & secrets > New client secret.")
    dialog.answer(f"{ASK_TENANT} [{TENANT}]: ")
    dialog.answer(f"{ASK_CLIENT} [{CLIENT}]: ")
    dialog.answer(ASK_SECRET + KEEP, "new~one")
    dialog.expect("Sign-in         Microsoft Entra: new values")
    dialog.answer("Save and restart now? (yes/no) [yes]: ")
    assert dialog.end() == 0, dialog.out
    assert running.env_values()["AZURE_AD_CLIENT_SECRET"] == "new~one" and _changes(running) == RESTART
    assert "Who decides?" not in dialog.out and "To be administrator" not in dialog.out


@pytest.mark.parametrize("typed,status", [
    ([(SSO, "")], 0),
    ([(SSO, "1"), (f"{ASK_TENANT} [", ""), (f"{ASK_CLIENT} [", ""), (ASK_SECRET + KEEP, "")], 0),   # the same values
    ([(SSO, "2"), ("Client ID" + LATER, "")], 0),                                                    # later
    ([(SSO, "1"), (f"{ASK_TENANT} [", ""), (f"{ASK_CLIENT} [", ""), (ASK_SECRET + KEEP, "new~one"),
      ("Save and restart now? (yes/no) [yes]: ", "no")], 4),
], ids=["enter", "same", "later", "no"])
def test_sign_in_stays_as_it_is(running, typed, status):
    _with_entra(running)
    before = _settings(running)
    dialog = running.dialog("--sso")
    for question, text in typed:
        dialog.answer(question, text)
    assert dialog.end() == status and "Nothing was changed." in dialog.out, dialog.out
    assert _settings(running) == before and _changes(running) == []


def test_rules_are_entered_on_the_page_where_people_sign_in_already(running):
    """There they can be tried first, and put in order."""
    for groups, now in (({"people": 12}, "MindRouter decides"),
                        ({"decided_by": "both", "rules": [f"{FACULTY}=faculty"]}, "Entra rules, with exceptions (1 rule)")):
        _with_entra(running, **groups)
        dialog = running.dialog("--sso")
        dialog.answer(SSO, "5")
        dialog.expect(f"Groups: {now}. Change the rules, or who decides, here:")
        dialog.expect(f"https://{HOST}/admin/group-rules")
        assert dialog.end() == 0 and "Who decides?" not in dialog.out
