from re import split

import numpy as np
import kagglehub
import os
from pathlib import Path
import cv2

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)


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
    y_val = vl[:, -1]
    X_train = tr[:, :-1]
    X_test = ts[:, :-1]
    X_val = vl[:, :-1]

    modelos = {
        "RANDOM FOREST": {
            "step": "rf",
            "func": lambda: RandomForestClassifier(),
            "hiper": {
                "rf__n_estimators": [50, 100],
                "rf__criterion": ["gini", "entropy"],
                "rf__max_depth": [None, 10, 20],
                "rf__max_features": ["sqrt", "log2"],
            },
        },
        "SVM": {
            "step": "svm",
            "func": lambda: SVC(),
            "hiper": {
                "svm__C": [1.0],
                "svm__kernel": ["rbf"],
                "svm__gamma": ["scale", "auto"],
            },
        },
        "DECISION TREE": {
            "step": "dt",
            "func": lambda: DecisionTreeClassifier(random_state=42),
            "hiper": {
                "dt__criterion": ["gini", "entropy"],
                "dt__max_depth": [None, 5, 10, 15, 20, 30],
                "dt__ccp_alpha": [0.0, 0.005, 0.02],
            },
        },
        "KNN": {
            "step": "knn",
            "func": lambda: KNeighborsClassifier(),
            "hiper": {
                "knn__n_neighbors": [1, 3, 5, 11, 21, 35, 51],
                "knn__metric": ["euclidean", "manhattan"],
            },
        },
    }

    for nome, modelo in modelos.items():
        print(f" ---- {nome}")

        estimator = modelo["func"]()
        param_grid = modelo["hiper"]

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (modelo["step"], estimator),
            ]
        )

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=10,
            scoring="accuracy",
            n_jobs=-1,
            verbose=1,
        )

        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_

        print(" -- Resultados teste: ")
        y_pred = best_model.predict(X_test)
        print_resultados(y_test, y_pred)

        print(" -- Resultados validação: ")
        y_pred = best_model.predict(X_val)
        print_resultados(y_val, y_pred)

    modelos_estaticos = criar_conjunto_de_20_classificadores()
    print("\n ---- COMBINAÇÃO ESTÁTICA DE 20 CLASSIFICADORES")

    previsoes_teste = []
    previsoes_validacao = []

    for numero, modelo in enumerate(modelos_estaticos, start=1):
        modelo.fit(X_train, y_train)
        previsoes_teste.append(modelo.predict(X_test))
        previsoes_validacao.append(modelo.predict(X_val))
        print(f"Treinado modelo {numero:02d}/{len(modelos_estaticos):02d}")

    y_pred_teste = votacao_majoritaria(previsoes_teste)
    y_pred_validacao = votacao_majoritaria(previsoes_validacao)

    print("\n -- Resultado combinado - teste:")
    print_resultados(y_test, y_pred_teste)

    print("\n -- Resultado combinado - validação:")
    print_resultados(y_val, y_pred_validacao)


def criar_conjunto_de_20_classificadores():
    classificadores = []

    for neighbors in (1, 3, 5, 7, 11):
        classificadores.append(
            Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(
                    n_neighbors=neighbors,
                    metric="euclidean",
                )),
            ])
        )

    dt_configuracoes = (
        ("gini", None),
        ("gini", 5),
        ("gini", 10),
        ("entropy", None),
        ("entropy", 10),
    )
    for criterio, profundidade in dt_configuracoes:
        classificadores.append(
            Pipeline([
                ("scaler", StandardScaler()),
                ("dt", DecisionTreeClassifier(
                    criterion=criterio,
                    max_depth=profundidade,
                    random_state=42,
                )),
            ])
        )

    svm_configuracoes = (
        (0.1, "scale"),
        (1.0, "scale"),
        (1.0, "auto"),
        (10.0, "scale"),
        (10.0, "auto"),
    )
    for c, gamma in svm_configuracoes:
        classificadores.append(
            Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    C=c,
                    gamma=gamma,
                    kernel="rbf",
                )),
            ])
        )

    rf_configuracoes = (
        (50, "gini"),
        (50, "entropy"),
        (100, "gini"),
        (100, "entropy"),
        (200, "entropy"),
    )
    for n_estimators, criterio in rf_configuracoes:
        classificadores.append(
            Pipeline([
                ("scaler", StandardScaler()),
                ("rf", RandomForestClassifier(
                    n_estimators=n_estimators,
                    criterion=criterio,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=-1,
                )),
            ])
        )

    if len(classificadores) != 20:
        raise RuntimeError(
            f"O conjunto estático deve ter 20 classificadores, "
            f"mas possui {len(classificadores)}."
        )

    return classificadores


def votacao_majoritaria(previsoes):
    previsoes = np.asarray(previsoes)
    votos_finais = np.empty(previsoes.shape[1], dtype=np.asarray(previsoes).dtype)

    for indice in range(previsoes.shape[1]):
        valores, contagens = np.unique(previsoes[:, indice], return_counts=True)
        votos_finais[indice] = valores[np.argmax(contagens)]

    return votos_finais


def print_resultados(y, y_pred):
    acc = accuracy_score(y, y_pred) * 100
    f1_macro = f1_score(y, y_pred, average="macro") * 100
    f1_weighted = f1_score(y, y_pred, average="weighted") * 100
    print(f"Acurácia: {acc:.2f}%")
    print(f"F1-score (macro): {f1_macro:.2f}%")
    print(f"F1-score (weighted): {f1_weighted:.2f}%")

    cm_pct = confusion_matrix(y, y_pred, normalize="true") * 100
    print("\nMatriz de confusão:")
    print(np.round(cm_pct, 2))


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
            caminho_imagem = os.path.join(root, file)

            # Leitura da imagem conforme carregada do disco (-1 mantém os canais originais)
            imagem = cv2.imread(caminho_imagem, -1)

            data = zoneamento3x3(imagem)

            escrever_arquivo(f"{conjunto}.txt", data, label)


def zoneamento3x3(imagem):
    h, w = imagem.shape[:2]

    brancos = []
    pretos = []

    altura_bloco = h / 3
    largura_bloco = w / 3

    for i in range(3):
        for j in range(3):
            y_inicio = round(i * altura_bloco)
            y_fim = round((i + 1) * altura_bloco)
            x_inicio = round(j * largura_bloco)
            x_fim = round((j + 1) * largura_bloco)

            bloco = imagem[y_inicio:y_fim, x_inicio:x_fim]

            q_brancos = np.count_nonzero(bloco > 0)
            q_pretos = np.count_nonzero(bloco == 0)

            brancos.append(q_brancos)
            pretos.append(q_pretos)

    return brancos + pretos


def escrever_arquivo(filename, data, label):
    path = Path("./data")
    path.mkdir(parents=True, exist_ok=True)
    path = f"{path}/{filename}"
    with open(path, "a", encoding="utf-8") as f:
        formatted_attrs = " ".join(map(str, data))
        f.write(f"{formatted_attrs} {label}\n")


def limpar_arquivos():
    Path("./data").mkdir(parents=True, exist_ok=True)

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

