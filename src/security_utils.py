import os

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}

# 常见图像格式的文件头（Magic Number）
_MAGIC_SIGNATURES = (
    (b'\xff\xd8\xff', 'jpeg'),
    (b'\x89PNG\r\n\x1a\n', 'png'),
)


def validate_image_file(file_path: str) -> tuple[bool, str | None]:
    """
    后缀名 + 魔术字双重校验。
    返回 (是否通过, 错误信息)。
    """
    if not file_path or not os.path.isfile(file_path):
        return False, '无效的文件路径'

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, '仅支持 .jpg、.jpeg、.png 格式的图像文件'

    try:
        with open(file_path, 'rb') as f:
            header = f.read(12)
    except OSError:
        return False, '无法读取上传的文件'

    if not header:
        return False, '文件为空'

    for signature, _fmt in _MAGIC_SIGNATURES:
        if header.startswith(signature):
            return True, None

    # WebP（Gradio 默认临时格式）：RIFF....WEBP
    if len(header) >= 12 and header[:4] == b'RIFF' and header[8:12] == b'WEBP':
        return True, None

    return False, '文件内容与后缀不匹配，请上传真实的图像文件'
