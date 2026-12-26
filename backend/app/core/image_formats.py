############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# image_formats.py: The picture formats the gateway will decode
#
############################################################

"""Which Pillow decoders may read an uploaded picture.

``Image.open(data)`` alone tries every decoder Pillow ships (more than 40:
PSD, FLI, DDS, SPIDER, EPS and so on), chosen from the bytes, whatever the
file was called. Users never need those, and most of Pillow's memory-safety
and denial-of-service advisories are in them. Every ``Image.open`` in the app
passes ``formats=`` with one of these tuples (or a narrower list); anything
else is refused as unreadable. ``test_image_formats.py`` enforces it.

Multi-picture JPEGs (MPO, written by many phones) still open: the JPEG
decoder recognises them itself.
"""

# What /v1/ocr documents and accepts, and the chat's image types.
DOCUMENT_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "TIFF", "BMP")
