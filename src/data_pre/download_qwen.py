from modelscope import snapshot_download

# 指定下载目录，建议放在 LlamaFactory 同级目录下的 models 文件夹
model_dir = snapshot_download(
    'qwen/Qwen2.5-7B-Instruct',
    cache_dir='./models',
    revision='master'
)

print(f"模型下载路径: {model_dir}")