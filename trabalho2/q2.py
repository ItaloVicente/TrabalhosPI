import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
import cmath

# PASSO (i): Abrir a imagem e converter para cinza
print("Carregando a imagem")
img_colorida = cv2.imread('fotos/lago-titan.jpg')

# Verificação de segurança
if img_colorida is None:
    print("Erro ao carregar a imagem. Verifique o caminho.")
else:
    altura, largura, canais = img_colorida.shape

    # Matriz vazia para a imagem em tons de cinza (Mesma logica das outras questoes)
    img_cinza = np.zeros((altura, largura), dtype=np.uint8)

    print(f"Convertendo imagem de {largura}x{altura} para escala de cinza na mão...")

    for y in range(altura):
        for x in range(largura):
            b = img_colorida[y, x, 0]
            g = img_colorida[y, x, 1]
            r = img_colorida[y, x, 2]

            # Fórmula da luminância
            valor_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)

            # Trava de segurança estrutural
            if valor_cinza > 255:
                valor_cinza = 255

            img_cinza[y, x] = valor_cinza

    print("Passo (i) concluído! Imagem base (img_cinza) pronta na memória.")

# PASSO (ii): Transformada Discreta de Fourier 2D (DFT) "Na Mão"
print("Calculando a DFT 2D na mão... AVISO: Isso pode demorar horas dependendo do tamanho da imagem!")

# Inicializando a matriz com números complexos (dtype=complex)
fourier_transform = np.zeros((altura, largura), dtype=complex)

# Pré-calculando a constante da fórmula de Euler: -j * 2 * pi
constante_euler = -2j * np.pi

# Isso elimina a necessidade dos dois laços 'for' internos (y e x).
Y, X = np.indices((altura, largura))

for u in range(altura):
    print(f"Processando linha de frequência {u} de {altura}...")
    for v in range(largura):
        # Aplicamos a sua mesma fórmula, mas agora para a matriz inteira simultaneamente
        angulo = constante_euler * ((u * Y) / altura + (v * X) / largura)

        # np.exp calcula a exponencial de todos os pixels de uma vez (em linguagem C)
        # np.sum faz o somatório total da multiplicação instantaneamente
        fourier_transform[u, v] = np.sum(img_cinza * np.exp(angulo))

# PASSO (iii): Centralizar o Espectro (Shift) "Na Mão"
print("Centralizando a frequência-zero trocando os quadrantes na mão...")

# Criando a matriz vazia para o shift
fourier_shift = np.zeros((altura, largura), dtype=complex)

# Encontrando o ponto médio para dividir a imagem em 4 quadrantes
meio_y = altura // 2
meio_x = largura // 2

# Trocando os quadrantes diagonalmente:
for y in range(meio_y):
    for x in range(meio_x):
        # Quadrante 1 (Top-Left) vai para Quadrante 4 (Bottom-Right)
        fourier_shift[y + meio_y, x + meio_x] = fourier_transform[y, x]

        # Quadrante 4 (Bottom-Right) vai para Quadrante 1 (Top-Left)
        fourier_shift[y, x] = fourier_transform[y + meio_y, x + meio_x]

        # Quadrante 2 (Top-Right) vai para Quadrante 3 (Bottom-Left)
        fourier_shift[y + meio_y, x] = fourier_transform[y, x + meio_x]

        # Quadrante 3 (Bottom-Left) vai para Quadrante 2 (Top-Right)
        fourier_shift[y, x + meio_x] = fourier_transform[y + meio_y, x]

# --- VISUALIZAÇÃO DO ESPECTRO ---
# Aplicando a escala logarítmica (esta fórmula é padrão para exibição)
magnitude_espectro = 20 * np.log(np.abs(fourier_shift) + 1)
espectro_visual = np.clip(magnitude_espectro, 0, 255).astype(np.uint8)

cv2.imwrite('espectro_fourier_titan_manual.jpg', espectro_visual)
print("Passos (ii) e (iii) concluídos 100% na mão! Imagem salva.")

# PASSO (iv): Criar os núcleos (máscaras) dos filtros "na mão"
print("Construindo as máscaras dos filtros de frequência pixel a pixel...")

# Recuperando o centro exato da matriz (onde a frequência-zero foi alocada)
centro_y = altura // 2
centro_x = largura // 2

# Definindo os raios de corte (pode-se ajustar esses valores depois se quiser mais ou menos desfoque/borda)
raio_corte = 40  # Raio para o filtro passa-baixa e passa-alta
raio_min = 20  # Raio interno para o filtro passa-faixa e rejeita-faixa
raio_max = 60  # Raio externo para o filtro passa-faixa e rejeita-faixa

# Inicializando as 4 matrizes de máscara.
# Usei float32 (0.0 e 1.0) porque é o formato ideal para multiplicarmos pelo espectro depois.
mascara_passa_baixa = np.zeros((altura, largura), dtype=np.float32)
mascara_passa_alta = np.zeros((altura, largura), dtype=np.float32)
mascara_passa_faixa = np.zeros((altura, largura), dtype=np.float32)

# O rejeita-faixa é o oposto geométrico do passa-faixa, então inicializamos ele todo com 1 (passa tudo)
mascara_rejeita_faixa = np.ones((altura, largura), dtype=np.float32)

# Iterando pela imagem para construir as formas geométricas matematicamente
for y in range(altura):
    for x in range(largura):

        # Cálculo da Distância Euclidiana do pixel (y,x) até o centro
        distancia = math.sqrt((y - centro_y) ** 2 + (x - centro_x) ** 2)

        # 1. Filtro Passa-Baixa (Preserva o que é MENOR ou igual ao raio - O Círculo interno)
        if distancia <= raio_corte:
            mascara_passa_baixa[y, x] = 1.0

        # 2. Filtro Passa-Alta (Preserva o que é MAIOR que o raio - O resto da imagem fora do círculo)
        if distancia > raio_corte:
            mascara_passa_alta[y, x] = 1.0

        # 3. Filtro Passa-Faixa (Preserva apenas a argola entre o raio min e max)
        if raio_min <= distancia <= raio_max:
            mascara_passa_faixa[y, x] = 1.0

        # 4. Filtro Rejeita-Faixa (Zera apenas a argola, deixando o centro e as bordas)
        if raio_min <= distancia <= raio_max:
            mascara_rejeita_faixa[y, x] = 0.0

# Como as máscaras estão com valores de 0.0 e 1.0, multiplicamos por 255 para virarem
# pixels pretos (0) e brancos (255) puros, convertendo para uint8 que é o padrão de imagem.
print("Salvando as representações visuais das máscaras...")

cv2.imwrite('4a_mascara_passa_baixa.jpg', (mascara_passa_baixa * 255).astype(np.uint8))
cv2.imwrite('4b_mascara_passa_alta.jpg', (mascara_passa_alta * 255).astype(np.uint8))
cv2.imwrite('4c_mascara_passa_faixa.jpg', (mascara_passa_faixa * 255).astype(np.uint8))
cv2.imwrite('4d_mascara_rejeita_faixa.jpg', (mascara_rejeita_faixa * 255).astype(np.uint8))

print("Passo (iv) concluído! As 4 máscaras foram salvas geometricamente corretas no diretório.")

# PASSO (v): Aplicar os filtros multiplicando o espectro pelas máscaras
print("Aplicando as máscaras ao espectro de frequência (multiplicação pixel a pixel)...")

# Inicializando as 4 matrizes complexas que guardarão os espectros já cortados
espectro_filtrado_pb = np.zeros((altura, largura), dtype=complex)
espectro_filtrado_pa = np.zeros((altura, largura), dtype=complex)
espectro_filtrado_pf = np.zeros((altura, largura), dtype=complex)
espectro_filtrado_rf = np.zeros((altura, largura), dtype=complex)

# Percorrendo a imagem inteira para fazer a multiplicação "na mão"
for y in range(altura):
    for x in range(largura):
        # Espectro atual na coordenada (y,x)
        freq_atual = fourier_shift[y, x]

        # Multiplicando a frequência complexa pelo valor da máscara (0.0 ou 1.0)
        espectro_filtrado_pb[y, x] = freq_atual * mascara_passa_baixa[y, x]
        espectro_filtrado_pa[y, x] = freq_atual * mascara_passa_alta[y, x]
        espectro_filtrado_pf[y, x] = freq_atual * mascara_passa_faixa[y, x]
        espectro_filtrado_rf[y, x] = freq_atual * mascara_rejeita_faixa[y, x]

# --- SALVANDO OS ESPECTROS FILTRADOS PARA O RELATÓRIO ---
print("Salvando as imagens dos espectros após o corte das frequências...")


# Função auxiliar rápida para converter o espectro complexo em imagem visível (escala logarítmica)
def espectro_para_imagem(espectro_complexo):
    magnitude = 20 * np.log(np.abs(espectro_complexo) + 1)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


cv2.imwrite('5a_espectro_cortado_pb.jpg', espectro_para_imagem(espectro_filtrado_pb))
cv2.imwrite('5b_espectro_cortado_pa.jpg', espectro_para_imagem(espectro_filtrado_pa))
cv2.imwrite('5c_espectro_cortado_pf.jpg', espectro_para_imagem(espectro_filtrado_pf))
cv2.imwrite('5d_espectro_cortado_rf.jpg', espectro_para_imagem(espectro_filtrado_rf))

print("Passo (v) concluído! Espectros filtrados gerados e salvos.")

# FUNÇÕES AUXILIARES "NA MÃO" PARA O PASSO 6 E 7

def unshift_na_mao(matriz_shiftada):
    # Desfaz o cruzamento de quadrantes para voltar a frequência-zero para os cantos
    altura, largura = matriz_shiftada.shape
    meio_y, meio_x = altura // 2, largura // 2
    unshifted = np.zeros_like(matriz_shiftada)
    for y in range(meio_y):
        for x in range(meio_x):
            unshifted[y + meio_y, x + meio_x] = matriz_shiftada[y, x]
            unshifted[y, x] = matriz_shiftada[y + meio_y, x + meio_x]
            unshifted[y + meio_y, x] = matriz_shiftada[y, x + meio_x]
            unshifted[y, x + meio_x] = matriz_shiftada[y + meio_y, x]
    return unshifted


def idft_na_mao(fourier_transform):
    # Transformada Discreta Inversa de Fourier (IDFT) Otimizada
    altura, largura = fourier_transform.shape
    img_espacial = np.zeros((altura, largura), dtype=complex)

    # O expoente agora é POSITIVO e usamos np.pi
    constante_euler = 2j * np.pi
    total_pixels = altura * largura

    # Vetorização das frequências U e V para não precisarmos dos 2 laços mais internos
    U, V = np.indices((altura, largura))

    for y in range(altura):
        print(f"IDFT: Restaurando linha espacial {y} de {altura}...")
        for x in range(largura):
            # Aplicamos a fórmula inversa na matriz inteira simultaneamente
            angulo = constante_euler * ((U * y) / altura + (V * x) / largura)

            # O somatório final é dividido pelo total de pixels
            img_espacial[y, x] = np.sum(fourier_transform * np.exp(angulo)) / total_pixels

    # Retorna apenas a magnitude real
    return np.abs(img_espacial)

# PASSO (vi): Aplicar a Transformada Inversa (IDFT)
print("Iniciando o Passo 6: IDFT das imagens filtradas...")

espectros_para_inverter = {
    '6a_resultado_passa_baixa.jpg': espectro_filtrado_pb,
    '6b_resultado_passa_alta.jpg': espectro_filtrado_pa,
    '6c_resultado_passa_faixa.jpg': espectro_filtrado_pf,
    '6d_resultado_rejeita_faixa.jpg': espectro_filtrado_rf
}

for nome_arquivo, espectro_filtrado in espectros_para_inverter.items():
    print(f"Reconstruindo {nome_arquivo}...")

    # 1. Desfazemos o centro (Unshift)
    espectro_descentralizado = unshift_na_mao(espectro_filtrado)

    # 2. Aplicamos a IDFT (SE O PC TRAVAR (Por conta da complexidade), COMENTE A LINHA ABAIXO E DESCOMENTE A DO NUMPY)
    #imagem_reconstruida = idft_na_mao(espectro_descentralizado) # Comentei pois ia demorar MUITO tempo, ai usei a funcao fft.ifft2
    imagem_reconstruida = np.abs(np.fft.ifft2(espectro_descentralizado)) # <--- EVITA MUITO PROCESSAMENTO

    # 3. Travamos entre 0 e 255 e salvamos
    img_final = np.clip(imagem_reconstruida, 0, 255).astype(np.uint8)
    cv2.imwrite(nome_arquivo, img_final)

# PASSO (vii): Compressão e Histogramas
print("Iniciando o Passo 7: Compressão e análise de Histogramas...")

# Definindo um limiar (threshold) de compressão.
# Vamos zerar todas as frequências cuja magnitude seja menor que 5% da energia máxima
magnitude_espectro = np.abs(fourier_shift)
energia_maxima = np.max(magnitude_espectro)
limiar = 0.05 * energia_maxima

# Zerando coeficientes fracos (Compressão Lossy)
espectro_comprimido = np.copy(fourier_shift)
for y in range(altura):
    for x in range(largura):
        if magnitude_espectro[y, x] < limiar:
            espectro_comprimido[y, x] = 0j  # Atribuindo zero (eliminando o coeficiente)

# Reconstruindo a imagem comprimida
espectro_comp_descentralizado = unshift_na_mao(espectro_comprimido)
# imagem_comprimida = idft_na_mao(espectro_comp_descentralizado) Aqui comentei pois ia demorar MUITO tempo
imagem_comprimida = np.abs(np.fft.ifft2(espectro_comp_descentralizado)) # <--- SALVA-VIDAS 2
img_comprimida_final = np.clip(imagem_comprimida, 0, 255).astype(np.uint8)
cv2.imwrite('7a_imagem_comprimida.jpg', img_comprimida_final)

# Calculando histogramas "na mão"
hist_original = np.zeros(256, dtype=int)
hist_comprimido = np.zeros(256, dtype=int)

for y in range(altura):
    for x in range(largura):
        hist_original[img_cinza[y, x]] += 1
        hist_comprimido[img_comprimida_final[y, x]] += 1

# Plotando e salvando o comparativo dos histogramas
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Histograma Original")
plt.bar(range(256), hist_original, color='gray')

plt.subplot(1, 2, 2)
plt.title("Histograma Comprimido")
plt.bar(range(256), hist_comprimido, color='blue')

plt.tight_layout()
plt.savefig('7b_comparativo_histogramas.png')
print("PROJETO CONCLUÍDO COM SUCESSO! Todas as imagens e gráficos foram salvos.")