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
        print(root)
        # for file in files:
        #     # processar imagem
            

def processar_imagem(imagem):
    pass

def escrever_arquivo(path, data, label):
    with open(path, "w", encoding="utf-8") as f:
        for attr in data:
            formatted_attrs = " ".join(map(str, attr))
            f.write(f"{formatted_attrs} {label}\n")
            
if __name__ == "__main__":
    main()