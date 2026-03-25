# Essa foto escolhida do sistema solar pois tem diferentes cores e isso vai gerar diferentes
# intensidades de cinza, e quando formos diminuindo os níveis de cinza com a
# quantização vamos ter diferentes análises.

import cv2
import numpy as np
import matplotlib.pyplot as plt

filename = 'fotos/sistem-solar.jpg'
img_original_bgr = cv2.imread(filename)

altura, largura, canais = img_original_bgr.shape

#Convertendo para cinza (como sempre)
img_a_cinza = np.zeros((altura, largura), dtype=np.uint8)
for y in range(altura):
    for x in range(largura):
        b, g, r = img_original_bgr[y, x]  # OpenCV carrega como BGR

        # Fórmula da Luminância
        valor_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)

        # Garantimos que não exceda 255
        if valor_cinza > 255: valor_cinza = 255
        img_a_cinza[y, x] = valor_cinza

# Defini a lista de níveis desejados (conforme as figuras da questao 6).
# O PDI entende isso como profundidade de bits (N = 2^k, onde k é o número de bits).
# k = 8 bits (256 níveis), 6 bits (64 níveis), ..., 1 bit (2 níveis).
# A fórmula para quantizar para N níveis é:
# novo_valor = int(valor_original / (256/N)) * (256/N)
# Isso cria degraus discretos na intensidade.

lista_quantizacoes = [
        (64, 'b_64_nivels.jpg', '(b) 64 níveis (6-bit)'),
        (32, 'c_32_nivels.jpg', '(c) 32 níveis (5-bit)'),
        (16, 'd_16_nivels.jpg', '(d) 16 níveis (4-bit)'),
        (8,  'e_8_nivels.jpg',  '(e) 8 níveis (3-bit)'),
        (4,  'f_4_nivels.jpg',  '(f) 4 níveis (2-bit)'),
        (2,  'g_2_nivels.jpg',  '(g) 2 níveis (1-bit, Binária)')
    ]

img_resultados = []

print("Iniciando a quantização em diferentes níveis na mão...")

# Percorremos cada par (níveis, nome_arquivo) da lista
for num_nivels, fname, titulo in lista_quantizacoes:
    print(f"Quantizando para {num_nivels} níveis ({titulo.split('(')[-1].split(')')[0]})...")

    # Criamos a matriz vazia para a nova imagem
    img_quantizada = np.zeros((altura, largura), dtype=np.uint8)

    # Calculamos o tamanho de cada "degrau" de intensidades
    tamanho_degrau = int(256 / num_nivels)

    # Percorremos a imagem pixel a pixel (estritamente na mão)
    for y in range(altura):
        for x in range(largura):
            # Pegamos o valor original (0-255)
            valor_original = img_a_cinza[y, x]

            # Aplicamos a fórmula de quantização uniforme para saber a nova intensidade do pixel
            novo_valor = int(valor_original / tamanho_degrau) * tamanho_degrau

            # Salvamos na nova imagem
            img_quantizada[y, x] = novo_valor

    # Salva para o mosaico
    img_resultados.append((img_quantizada, titulo))


# Aqui estou apenas gerando o Mosaico de Comparação (Tira Final)
print("Gerando tira de comparação visual final...")

# Criamos uma tira horizontal de 7 imagens para comparar todas.
fig, axes = plt.subplots(1, 7, figsize=(25, 5))

# Organizando a lista final para o laço
config_mosaico = [
    (img_a_cinza, '(a) 256 níveis (8-bit)')
]
# Adicionamos os resultados da quantização
for img, titulo in img_resultados:
    config_mosaico.append((img, titulo))

# Populando o mosaico
for i in range(7):
    imagem, titulo = config_mosaico[i]
    axes[i].imshow(imagem, cmap='gray', vmin=0, vmax=255)
    axes[i].set_title(titulo, fontsize=12)
    axes[i].axis('off')  # Escondemos os eixos

plt.tight_layout()
collage_name = 'quantizacao_sistema_solar_tira.png'
plt.savefig(collage_name, dpi=300, bbox_inches='tight')
print(f"Sucesso total! Tira de comparação salva em '{collage_name}'")

"""
A análise da tira de quantização revela um importante trade-off (compromisso) entre a eficiência computacional e a 
preservação de detalhes da imagem. Observa-se que até 32 níveis (5-bit), os detalhes das superfícies dos planetas ainda 
são bem preservados e nitidamente distinguíveis. Reduzir a profundidade de bits até esse ponto é uma estratégia 
vantajosa, pois diminui o espaço de armazenamento necessário para a cor de cada pixel, tornando o processamento do 
algoritmo significativamente mais rápido sem grande prejuízo visual. No entanto, ao forçar quantizações mais agressivas,
o custo visual se torna alto. Em casos com poucos níveis (como 4 ou 2), a perda de informação é severa: as texturas 
somem e mal se consegue diferenciar astros complexos, como Júpiter ou o Sol, que se transformam em blocos sólidos de 
cinza. Portanto, a quantização exige equilibrar a necessidade de velocidade de processamento com a fidelidade de detalhes exigida.
"""