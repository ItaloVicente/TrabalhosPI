import cv2
import numpy as np
import os

# 1. FUNÇÃO DE CONVOLUÇÃO "NA MÃO"
def aplicar_filtro_na_mao(img_cinza, kernel):
    altura, largura = img_cinza.shape
    k_altura, k_largura = kernel.shape

    # Encontrando o "centro" da máscara (offset)
    offset_y = k_altura // 2
    offset_x = k_largura // 2

    # Criando a imagem com Zero-Padding para tratar as bordas, basicamente colocar 0s para nao dar erro de busca nas bordas
    # Adicionei uma margem preta ao redor da imagem original
    img_padded = np.zeros((altura + 2 * offset_y, largura + 2 * offset_x), dtype=np.uint8)
    for y in range(altura):
        for x in range(largura):
            img_padded[y + offset_y, x + offset_x] = img_cinza[y, x]

    # Matriz para a imagem resultante (usamos float temporariamente para evitar estouro numérico)
    img_resultado = np.zeros((altura, largura), dtype=np.float32)

    # Percorrendo a imagem original pixel a pixel
    for y in range(altura):
        for x in range(largura):
            soma = 0.0

            # Percorrendo a máscara de convolução
            for ky in range(k_altura):
                for kx in range(k_largura):
                    # Multiplicando o pixel vizinho (da imagem com padding) pelo peso da máscara
                    pixel_vizinho = img_padded[y + ky, x + kx]
                    peso = kernel[ky, kx]
                    soma += pixel_vizinho * peso

            # Filtros detectores de borda geram números negativos.
            # Tirar o valor absoluto garante que as bordas fiquem visíveis (brancas) em um fundo escuro.
            img_resultado[y, x] = abs(soma)

    # Travando os valores entre 0 e 255 e convertendo para o formato de imagem
    img_final = np.clip(img_resultado, 0, 255).astype(np.uint8)
    return img_final


# 2. CARREGAMENTO E PREPARAÇÃO
print("Carregando a imagem")
img_colorida = cv2.imread('fotos/lago-titan.jpg')
altura, largura, canais = img_colorida.shape

# Conversão manual para cinza (luminância) que já fiz varias vezes
img_cinza = np.zeros((altura, largura), dtype=np.uint8)
for y in range(altura):
    for x in range(largura):
        b, g, r = img_colorida[y, x]
        valor = int(0.299 * r + 0.587 * g + 0.114 * b)
        img_cinza[y, x] = min(valor, 255)


# 3. DEFINIÇÃO DAS MÁSCARAS (FILTROS DA QUESTAO)
# Transformando as tabelas da sua imagem em matrizes NumPy
filtros = {}

# h1: Realce de bordas (Sharpen / Laplacian variant)
filtros['h1'] = np.array([
    [0, 0, -1, 0, 0],
    [0, -1, -2, -1, 0],
    [-1, -2, 16, -2, -1],
    [0, -1, -2, -1, 0],
    [0, 0, -1, 0, 0]
], dtype=np.float32)

# h2: Suavização Gaussiana (Blur) - Normalizado por 1/256
filtros['h2'] = np.array([
    [1, 4, 6, 4, 1],
    [4, 16, 24, 16, 4],
    [6, 24, 36, 24, 6],
    [4, 16, 24, 16, 4],
    [1, 4, 6, 4, 1]
], dtype=np.float32) / 256.0

# h3: Detector de bordas verticais (Sobel Horizontal)
filtros['h3'] = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

# h4: Detector de bordas horizontais (Sobel Vertical)
filtros['h4'] = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
], dtype=np.float32)

# h5: Filtro Passa-Altas (Laplaciano clássico 3x3)
filtros['h5'] = np.array([
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1]
], dtype=np.float32)

# h6: Filtro de Média Simples (Box Blur) - Normalizado por 1/9
filtros['h6'] = np.array([
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1]
], dtype=np.float32) / 9.0

# h7: Realce direcional
filtros['h7'] = np.array([
    [-1, -1, 2],
    [-1, 2, -1],
    [2, -1, -1]
], dtype=np.float32)

# h8: Realce direcional (diagonal oposta)
filtros['h8'] = np.array([
    [2, -1, -1],
    [-1, 2, -1],
    [-1, -1, 2]
], dtype=np.float32)

# h9: Motion Blur (Desfoque de movimento na diagonal) - 9x9 normalizado por 1/9
filtros['h9'] = np.array([
    [1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1],
], dtype=np.float32) / 9.0

# h10: Filtro Híbrido (Realce com suporte estendido) - Normalizado por 1/8
filtros['h10'] = np.array([
    [-1, -1, -1, -1, -1],
    [-1, 2, 2, 2, -1],
    [-1, 2, 8, 2, -1],
    [-1, 2, 2, 2, -1],
    [-1, -1, -1, -1, -1]
], dtype=np.float32) / 8.0

# h11: Detector de bordas diagonais
filtros['h11'] = np.array([
    [-1, -1, 0],
    [-1, 0, 1],
    [0, 1, 1]
], dtype=np.float32)

# 4. EXECUÇÃO E SALVAMENTO
# Criando uma pasta para salvar os resultados
if not os.path.exists('resultados_filtros'):
    os.makedirs('resultados_filtros')

# Salvando a imagem monocromática base
cv2.imwrite('resultados_filtros/0_lago-titan-cinza-base.jpg', img_cinza)

# Loop principal para aplicar todos os 11 filtros
for nome_filtro, mascara in filtros.items():
    print(
        f"Processando filtro {nome_filtro} (Tamanho: {mascara.shape[0]}x{mascara.shape[1]}). Pode demorar um pouco...")

    img_filtrada = aplicar_filtro_na_mao(img_cinza, mascara)

    caminho_salvar = f"resultados_filtros/{nome_filtro}_lago_titan.jpg"
    cv2.imwrite(caminho_salvar, img_filtrada)
    print(f"-> {nome_filtro} concluído e salvo!\n")

print("TODOS OS 11 FILTROS FORAM APLICADOS COM SUCESSO!")