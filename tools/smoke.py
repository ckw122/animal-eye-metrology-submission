"""Check a running service from the host with Python's standard library."""
import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.request


def smoke(url: str, health_only: bool = False) -> None:
    for attempt in range(30):
        try:
            with urllib.request.urlopen(url + "/health", timeout=8) as response:
                assert json.load(response) == {"weights": "verified", "device": "cpu"}
                break
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 29:
                raise
            time.sleep(1)
    print("CPU model files verified")
    if health_only:
        return
    with urllib.request.urlopen(url + "/api/examples/555705", timeout=5) as response:
        image = response.read()
    digest = hashlib.sha256(image).hexdigest()
    assert digest == "33cbe32cfb91e75486c65ad18c5ae9e824127512a41a785e470fe418af1bca1b"
    data = (b'--smoke-boundary\r\nContent-Disposition: form-data; name="file"; filename="sample.jpg"\r\n'
            b"Content-Type: image/jpeg\r\n\r\n" + image + b"\r\n--smoke-boundary--\r\n")
    request = urllib.request.Request(url + "/api/measure", data=data,
                                     headers={"Content-Type": "multipart/form-data; boundary=smoke-boundary"})
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    assert result["status"] == "ok" and result["unit"] == "px" and result["sha256"] == digest
    a, b = result["animals"]
    pair, = result["pairs"]
    values = [a["ipd_px"], b["ipd_px"], pair["right_eye_px"]]
    for measured, expected in zip(values, [45.14, 50.71, 111.69]):
        assert math.isclose(measured, expected, abs_tol=1.0), values
    print("COCO 555705 / A, B, right pair (px):", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--health-only", action="store_true")
    args = parser.parse_args()
    smoke(args.url.rstrip("/"), args.health_only)
