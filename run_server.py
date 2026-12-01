"""
Launch RTSAM for live phone audio.

    python run_server.py

Starts ONE process with two listeners sharing the same app state:
  * http://localhost:8000/dashboard        - counselor dashboard on this computer
  * https://<LAN-IP>:8443/phone            - page the phone opens (scan the QR code)

Mobile browsers only allow microphone access on HTTPS pages, so a self-signed
certificate for this computer's LAN IP is generated in ./certs on first run.
The phone will show a certificate warning once: tap "Advanced" -> "Proceed".

Environment variables:
  RTSAM_HTTP_PORT (8000), RTSAM_HTTPS_PORT (8443), RTSAM_HOST (0.0.0.0),
  RTSAM_WHISPER_MODEL (base on CPU / small on GPU), RTSAM_PUBLIC_URL (tunnel URL).
"""
import asyncio
import datetime
import ipaddress
import os
import socket
import sys
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parent
CERT_DIR = BASE_DIR / "certs"
CERT_FILE = CERT_DIR / "rtsam-cert.pem"
KEY_FILE = CERT_DIR / "rtsam-key.pem"

HOST = os.environ.get("RTSAM_HOST", "0.0.0.0")
HTTP_PORT = int(os.environ.get("RTSAM_HTTP_PORT", "8000"))
HTTPS_PORT = int(os.environ.get("RTSAM_HTTPS_PORT", "8443"))


def _lan_ips() -> list[str]:
    sys.path.insert(0, str(BASE_DIR))
    from main import lan_ip_addresses  # reuse the same detection as the API
    return lan_ip_addresses()


def ensure_certificate(ips: list[str]) -> None:
    """Create (or refresh, if the LAN IP changed) a self-signed cert for localhost + LAN IPs."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    wanted = set(ips) | {"127.0.0.1"}
    if CERT_FILE.exists() and KEY_FILE.exists():
        try:
            cert = x509.load_pem_x509_certificate(CERT_FILE.read_bytes())
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            have = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
            not_expired = cert.not_valid_after_utc > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=7)
            if wanted <= have and not_expired:
                return
        except Exception:
            pass

    CERT_DIR.mkdir(exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "RTSAM Local Server"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "RTSAM Dev"),
    ])
    alt_names = [x509.DNSName("localhost"), x509.DNSName(socket.gethostname())]
    alt_names += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in sorted(wanted)]
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    KEY_FILE.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ))
    CERT_FILE.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"[rtsam] Generated self-signed certificate for: {', '.join(sorted(wanted))}")


async def serve() -> None:
    from main import app

    common = dict(app=app, host=HOST, log_level="info", ws_max_size=4 * 1024 * 1024)
    http = uvicorn.Server(uvicorn.Config(port=HTTP_PORT, **common))
    https = uvicorn.Server(uvicorn.Config(
        port=HTTPS_PORT, ssl_certfile=str(CERT_FILE), ssl_keyfile=str(KEY_FILE), **common
    ))
    # Only one server should install signal handlers / own the lifespan warm-up.
    https.config.lifespan = "off"
    await asyncio.gather(http.serve(), https.serve())


def main() -> None:
    ips = _lan_ips()
    ensure_certificate(ips)
    bar = "=" * 72
    print(bar)
    print(" RTSAM live triage server")
    print(f"   Dashboard (this PC):  http://localhost:{HTTP_PORT}/dashboard")
    for ip in ips:
        print(f"   Phone page (LAN):     https://{ip}:{HTTPS_PORT}/phone   <- or scan the QR on the dashboard")
    if not ips:
        print("   ! No LAN IP detected - connect this PC to the same Wi-Fi/hotspot as the phone.")
    print("   Phone & PC must be on the same Wi-Fi. Accept the certificate warning once on the phone.")
    print(bar, flush=True)
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
