from re import split

import numpy as np
import kagglehub
import os


def main():
    path = kagglehub.dataset_download("amitamola/mathematics-symbols-data")
    path += "/final_symbols_split_ttv"

    print("Path to dataset files:", path)

    """ 
    Extrair características: treino, teste e validação  e escrever em txts
    """

    extrair_caracteristicas(path)

    # tr = np.loadtxt('treino.txt')
    # ts = np.loadtxt('teste.txt')
    # vl = np.loadtxt('validacao.txt')

    # y_test  = ts[:, -1]
    # y_train = tr[:, -1]
    # X_train = tr[:, 1 : -1]
    # X_test  = ts[:, 1 : -1]


def extrair_caracteristicas(directory):
    for root, _, files in os.walk(directory):
        split_root = root.split("/")

        conjunto = nome_conjunto(split_root[-2])
        if conjunto == "":
            continue

        label = definir_label(split_root[-1])
        if label == "":
            continue

        for file in files:
            print(f"{conjunto}: {file} -> {label}")
            # processar imagem


def processar_imagem(imagem):
    pass


def escrever_arquivo(path, data, label):
    with open(path, "w", encoding="utf-8") as f:
        for attr in data:
            formatted_attrs = " ".join(map(str, attr))
            f.write(f"{formatted_attrs} {label}\n")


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

