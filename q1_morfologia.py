import cv2
import numpy as np
import os

def processar_questao_1_final():
    # Criar pasta de output se não existir
    output_dir = 'output_q1'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Ler a imagem "brain.jpg"
    img_path = 'brain.jpg'
    img = cv2.imread(img_path)
    if img is None:
        print(f"Erro: Não foi possível carregar a imagem {img_path}")
        return

    # Pegar dimensões da imagem para a lógica de filtro
    img_h, img_w = img.shape[:2]

    # 2. Converter para Monocromática (tons de cinza)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(output_dir, '1_grayscale.jpg'), gray)

    # 3. Filtro passa baixas e filtro de mediana para tirar ruído
    blur_passa_baixas = cv2.GaussianBlur(gray, (5, 5), 0)
    img_filtrada = cv2.medianBlur(blur_passa_baixas, 5)
    cv2.imwrite(os.path.join(output_dir, '2_filtrada.jpg'), img_filtrada)

    # 4. Binarização: Um limiar de 160 destaca bem o tumor e o crânio, escurecendo o resto.
    _, img_bin = cv2.threshold(img_filtrada, 160, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(output_dir, '3_binarizada.jpg'), img_bin)

    # 5. Utilizar operações de abertura e fechamento
    # Abertura leve (5x5) para limpar poeira/ruídos pequenos
    kernel_abertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    img_abertura = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, kernel_abertura)
    
    # Fechamento (9x9) para garantir que o tumor seja um bloco branco sólido e sem buracos
    kernel_fechamento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    img_morfologica = cv2.morphologyEx(img_abertura, cv2.MORPH_CLOSE, kernel_fechamento)
    cv2.imwrite(os.path.join(output_dir, '4_morfologia.jpg'), img_morfologica)

    # 6. Utilizar funções de elementos conexos para identificar o tumor
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img_morfologica, connectivity=8)
    
    maior_area_valida = 0
    label_tumor = -1
    
    # O loop começa no 1 para ignorar o fundo (background que é o label 0)
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # A LÓGICA PRINCIPAL: Ignorar elementos massivos como o crânio.
        # Se a largura ou altura do objeto for maior que 60% da imagem, nós o ignoramos.
        if w > 0.6 * img_w or h > 0.6 * img_h:
            continue
            
        # Dos que sobraram, pegamos o de maior área (que será o tumor)
        if area > maior_area_valida:
            maior_area_valida = area
            label_tumor = i

    # Criar uma máscara contendo apenas o tumor isolado
    tumor_isolado = np.zeros_like(img_morfologica)
    resultado_final = img.copy()

    if label_tumor != -1:
        # Pinta a máscara de branco apenas onde está o tumor
        tumor_isolado[labels == label_tumor] = 255
        
        # Desenha a Bounding Box no resultado final usando as estatísticas do tumor
        x = stats[label_tumor, cv2.CC_STAT_LEFT]
        y = stats[label_tumor, cv2.CC_STAT_TOP]
        w = stats[label_tumor, cv2.CC_STAT_WIDTH]
        h = stats[label_tumor, cv2.CC_STAT_HEIGHT]
        cv2.rectangle(resultado_final, (x, y), (x+w, y+h), (0, 0, 255), 2)

    cv2.imwrite(os.path.join(output_dir, '5_tumor_isolado.jpg'), tumor_isolado)
    cv2.imwrite(os.path.join(output_dir, '6_resultado_final.jpg'), resultado_final)
    print("Questão 1 concluída com sucesso. Verifique os resultados em /output_q1")

if __name__ == "__main__":
    processar_questao_1_final()