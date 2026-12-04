from re import split

import numpy as np
import kagglehub
import os
from pathlib import Path


def main():
    path = kagglehub.dataset_download("amitamola/mathematics-symbols-data")
    path += "/final_symbols_split_ttv"

    print("Path to dataset files:", path)

    """ 
    Extrair características: treino, teste e validação  e escrever em txts
    """

    extrair_caracteristicas(path)

    tr = np.loadtxt("data/train.txt")
    ts = np.loadtxt("data/test.txt")
    vl = np.loadtxt("data/val.txt")

    y_test = ts[:, -1]
    y_train = tr[:, -1]
    X_train = tr[:, 1:-1]
    X_test = ts[:, 1:-1]

    # usar classificadores

    # RF

    # KNN

    # DT

    # SVM


def extrair_caracteristicas(directory):
    limpar_arquivos()

    for root, _, files in os.walk(directory):
        split_root = root.split("/")

        conjunto = nome_conjunto(split_root[-2])

        label = definir_label(split_root[-1])

        if conjunto == "" or label == "":
            continue

        for file in files:
            # print(f"{conjunto}: {file} -> {label}")

            # processar imagem
            data = processar_imagem(file)

            escrever_arquivo(f"{conjunto}.txt", data, label)


def processar_imagem(imagem):
    return [1]


def escrever_arquivo(filename, data, label):
    path = Path("./data")
    path.mkdir(parents=True, exist_ok=True)
    path = f"{path}/{filename}"
    with open(path, "a", encoding="utf-8") as f:
        formatted_attrs = " ".join(map(str, data))
        f.write(f"{formatted_attrs} {label}\n")


def limpar_arquivos():
    files = ["train", "test", "val"]
    for file in files:
        with open(f"data/{file}.txt", "w", encoding="utf-8") as f:
            f.write("")


def definir_label(val):
    match val:
        case "zero":
            return 0
        case "one":
            return 1
        case "two":
            return 2
        case "three":
            return 3
        case "four":
            return 4
        case "five":
            return 5
        case "six":
            return 6
        case "seven":
            return 7
        case "eight":
            return 8
        case "nine":
            return 9
        case "add":
            return 10
        case "subtract":
            return 11
        case "divide":
            return 12
        case "multiply":
            return 13
        case _:
            return ""


def nome_conjunto(name):
    if name == "test" or name == "train" or name == "val":
        return name
    return ""


if __name__ == "__main__":
    main()

