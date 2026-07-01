import cv2
import numpy as np
import os

def processar_questao_2():
    # Criar pasta de output se não existir
    output_dir = 'output_q2'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Ler a imagem "onion.jpg" (ajustado de "onio") [cite: 20]
    img_path = 'onion.jpg'
    img = cv2.imread(img_path)
    if img is None:
        print(f"Erro: Não foi possível carregar a imagem {img_path}")
        return

    # Reduzir a imagem se for muito grande para agilizar o K-means
    height, width = img.shape[:2]
    max_dim = 800
    if max(height, width) > max_dim:
        scale = max_dim / max(height, width)
        img = cv2.resize(img, (int(width * scale), int(height * scale)))

    # Preparar dados para o K-means: transformar a imagem num array 2D de pixels
    # e converter para float32, exigência do algoritmo no OpenCV.
    pixel_values = img.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    # Critérios de parada: MAX_ITER (máx iterações) e EPS (precisão desejada)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

    # 2. Testar diferentes quantidades de clusters (K) 
    # Vamos testar K=4, K=6 e K=8 para identificar qual melhor segmenta os vegetais.
    valores_k = [4, 6, 8, 10]

    for k in valores_k:
        print(f"Executando K-Means com K={k}...")
        
        # Executar algoritmo
        _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Converter centros de volta para uint8 (valores de pixels RGB/BGR válidos)
        centers = np.uint8(centers)
        
        # Mapear os labels resultantes de volta para as cores dos centros
        segmented_data = centers[labels.flatten()]
        
        # Remontar a imagem segmentada no formato original [cite: 22]
        segmented_image = segmented_data.reshape((img.shape))
        
        # Salvar resultado
        output_filename = os.path.join(output_dir, f'segmentacao_k{k}.jpg')
        cv2.imwrite(output_filename, segmented_image)
        
    print("Questão 2 concluída. Resultados salvos em /output_q2")

if __name__ == "__main__":
    processar_questao_2()