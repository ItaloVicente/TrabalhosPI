# Para essa questão 5, escolhi uma imagem astronômica um pouco mais ficcional mostrando os planetas do sistema solar que
# têm mais contraste, mais planetas em locais diferentes, e assim dá pra identificar melhor o quebra-cabeça, onde cada
# máscara de pixels foi parar.

import cv2
import numpy as np
import matplotlib.pyplot as plt

filename = 'fotos/sistem-solar.jpg'
img_original_bgr = cv2.imread(filename)

altura, largura, canais = img_original_bgr.shape

#Convertendo para escala de cinza, como sempre
img_cinza = np.zeros((altura, largura), dtype=np.uint8)

for y in range(altura):
    for x in range(largura):
        b = img_original_bgr[y, x, 0]
        g = img_original_bgr[y, x, 1]
        r = img_original_bgr[y, x, 2]

        # Fórmula da luminância
        pixel_cinza = int(0.299 * r + 0.587 * g + 0.114 * b)

        if pixel_cinza > 255: pixel_cinza = 255

        img_cinza[y, x] = pixel_cinza

# Calculando o maior múltiplo de 4 que cabe na imagem original
nova_altura = (altura // 4) * 4
nova_largura = (largura // 4) * 4

# Cortando a matriz descartando os pixels finais (se houver), a imagem ja eh 1001 x por 1001, mas eh so para garantir
img_A_pronta = img_cinza[0:nova_altura, 0:nova_largura]

# Calculamos o tamanho exato de cada um dos 16 blocos
altura_bloco = nova_altura // 4
largura_bloco = nova_largura // 4

# Matriz vazia para montar o quebra-cabeça final
img_final_mosaico = np.zeros((nova_altura, nova_largura), dtype=np.uint8)

# Tabela (c) da questão
nova_ordem_blocos = np.array([
    [6, 11, 13, 3],
    [8, 16, 1, 9],
    [12, 14, 2, 7],
    [4, 15, 10, 5]
])

# Percorremos as 4 linhas e 4 colunas do mosaico final e embaralho a imagem
for lin_destino in range(4):
    for col_destino in range(4):
        # Aqui coloco o bloco de pixels que a questao pediu
        num_bloco_origem = nova_ordem_blocos[lin_destino, col_destino]

        # Convertendo o número do bloco (1 a 16) para linha e coluna originais (0 a 3)
        lin_origem = (num_bloco_origem - 1) // 4
        col_origem = (num_bloco_origem - 1) % 4

        # Calculando as coordenadas (y_inicial, y_final) e (x_inicial, x_final) do bloco na imagem original
        y_ini_origem = lin_origem * altura_bloco
        y_fim_origem = y_ini_origem + altura_bloco

        x_ini_origem = col_origem * largura_bloco
        x_fim_origem = x_ini_origem + largura_bloco

        # Calculando as coordenadas de destino no mosaico novo
        y_ini_destino = lin_destino * altura_bloco
        y_fim_destino = y_ini_destino + altura_bloco

        x_ini_destino = col_destino * largura_bloco
        x_fim_destino = x_ini_destino + largura_bloco

        # Copiando o bloco da imagem original para a imagem nova usando fatiamento de matriz
        img_final_mosaico[y_ini_destino:y_fim_destino, x_ini_destino:x_fim_destino] = \
            img_A_pronta[y_ini_origem:y_fim_origem, x_ini_origem:x_fim_origem]

# ==========================================
# 5. Salvando o Resultado
# ==========================================
nome_arquivo = 'sistem_solar_embaralhado.jpg'
cv2.imwrite(nome_arquivo, img_final_mosaico)
print(f"Sucesso total! A imagem foi convertida para cinza e embaralhada. Salva como '{nome_arquivo}'")

# ANÁLISE DO RESULTADO:
# O mosaico final comprova que a imagem foi reordenada exatamente como a questão pedia.
# Como a foto escolhida possui vários astros bem distribuídos, cada planeta serve como um
# "marcador visual". Isso facilita muito a validação do código, pois permite confirmar a
# nova posição de cada bloco a olho nu.