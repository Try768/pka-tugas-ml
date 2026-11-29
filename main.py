import kagglehub

path = kagglehub.dataset_download(
    "prathamtripathi/drug-classification"
)

print("Path to dataset files:", path)