"""Validate camera JPEGs and prepare optional MCP image blocks."""
import base64
from io import BytesIO

from PIL import Image


def decode_camera_jpeg(jpeg: bytes) -> Image.Image:
    if (not 4 <= len(jpeg) <= 8 * 1024 * 1024
            or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
        raise ValueError("invalid camera JPEG")
    try:
        with BytesIO(jpeg) as stream:
            image = Image.open(stream, formats=["JPEG"])
            image.load()  # Validate the original even for a metadata-only observation.
        return image
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid camera JPEG") from exc


def inline_jpeg(jpeg: bytes, pixels: Image.Image, max_dim: int | None) -> dict[str, str]:
    """Encode a thumbnail from the decoded pixels only when the original exceeds the cap."""
    if max_dim and max(pixels.size) > max_dim:
        pixels.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        output = BytesIO()
        pixels.convert("RGB").save(output, format="JPEG", quality=82)
        jpeg = output.getvalue()
    return {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}
