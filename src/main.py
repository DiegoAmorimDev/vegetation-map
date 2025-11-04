import os
import cv2
import numpy as np
import json
import pandas as pd
from skimage import measure
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt

# =========================
# CONFIGURAÇÕES
# =========================
INPUT_DIR = "../data"
OUTPUT_DIR = "../results"

IMG_BEFORE = os.path.join(INPUT_DIR, "area2_after.jpg")
IMG_AFTER = os.path.join(INPUT_DIR, "area2_before.jpg")

SAVE_MASKS = True
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# FUNÇÕES AUXILIARES
# =========================
def carregar_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def equalizar_conjunto(img1, img2):
    """Equaliza brilho das duas imagens no mesmo espaço LAB."""
    def eq(img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_eq = cv2.equalizeHist(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)
    return eq(img1), eq(img2)

def calcular_vari(img):
    """Calcula VARI robusto e garante que vegetação tenha valores altos."""
    r = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    b = img[:, :, 2].astype(np.float32)
    vari = (g - r) / (g + r - b + 1e-5)
    vari = cv2.GaussianBlur(vari, (5, 5), 0)
    # Normalizar 0-1 no conjunto
    p1, p99 = np.percentile(vari, (1, 99))
    vari = np.clip(vari, p1, p99)
    vari_norm = (vari - p1) / (p99 - p1 + 1e-6)
    return vari_norm

def remover_ceu(img, mask):
    """Remove áreas com azul intenso."""
    blue = img[:, :, 2]
    limiar = np.percentile(blue, 95)
    mask[blue >= limiar] = 0
    return mask

def binarizar_vari(vari_ref, vari_alvo, ref_img):
    """
    Define limiar baseado apenas no before (estado original).
    Aplica o mesmo limiar nas duas imagens.
    """
    t_otsu = threshold_otsu(vari_ref)
    mask_before = (vari_ref >= t_otsu).astype(np.uint8)
    mask_after = (vari_alvo >= t_otsu).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    for m in [mask_before, mask_after]:
        cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    mask_before = remover_ceu(ref_img, mask_before)
    mask_after = remover_ceu(ref_img, mask_after)

    return mask_before, mask_after, t_otsu

def estatisticas(mask):
    total = int(np.sum(mask))
    labeled = measure.label(mask)
    props = measure.regionprops(labeled)
    areas = [int(p.area) for p in props]
    return total, areas

def patches_perdidos(mask_before, mask_after):
    labeled = measure.label(mask_before)
    lost = []
    for region in measure.regionprops(labeled):
        coords = region.coords
        if np.all(mask_after[coords[:, 0], coords[:, 1]] == 0):
            lost.append(region.area)
    return lost

# =========================
# EXECUÇÃO PRINCIPAL
# =========================
def main():
    print("🔹 Carregando imagens...")
    before = carregar_rgb(IMG_BEFORE)
    after = carregar_rgb(IMG_AFTER)

    print("🔹 Equalizando brilho conjunto...")
    before, after = equalizar_conjunto(before, after)

    print("🔹 Calculando VARI...")
    vari_b = calcular_vari(before)
    vari_a = calcular_vari(after)

    print(f"[debug] VARI before -> min={vari_b.min():.3f}, max={vari_b.max():.3f}, mean={vari_b.mean():.3f}")
    print(f"[debug] VARI after  -> min={vari_a.min():.3f}, max={vari_a.max():.3f}, mean={vari_a.mean():.3f}")

    print("🔹 Binarizando e removendo céu...")
    mask_b, mask_a, limiar = binarizar_vari(vari_b, vari_a, before)
    print(f"[info] Limiar Otsu baseado no before: {limiar:.4f}")

    veget_b, areas_b = estatisticas(mask_b)
    veget_a, areas_a = estatisticas(mask_a)

    abs_loss = max(0, veget_b - veget_a)
    loss_percent = (abs_loss / veget_b * 100) if veget_b > 0 else 0.0

    lost_patches = patches_perdidos(mask_b, mask_a)

    report = {
        "vegetation_pixels_before": veget_b,
        "vegetation_pixels_after": veget_a,
        "absolute_loss_pixels": abs_loss,
        "loss_percent": round(loss_percent, 2),
        "lost_patches_count": len(lost_patches),
        "lost_patches_mean_area": round(np.mean(lost_patches), 2) if lost_patches else 0.0,
        "limiar_otsu": round(limiar, 4)
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    json.dump(report, open(os.path.join(OUTPUT_DIR, "report.json"), "w"), indent=4)
    pd.DataFrame([report]).to_csv(os.path.join(OUTPUT_DIR, "report.csv"), index=False)

    if SAVE_MASKS:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "mask_before.png"), mask_b * 255)
        cv2.imwrite(os.path.join(OUTPUT_DIR, "mask_after.png"), mask_a * 255)

    print("\n=== RESULTADOS ===")
    print(f"Vegetation before: {veget_b}")
    print(f"Vegetation after:  {veget_a}")
    print(f"Perda absoluta:    {abs_loss}")
    print(f"Perda percentual:  {loss_percent:.2f}%")
    print("==========================")

    gerar_graficos(vari_b, vari_a, veget_b, veget_a, OUTPUT_DIR)
    gerar_mapa_sobreposicao(mask_b, mask_a, OUTPUT_DIR)
    gerar_grafico_fragmentacao(lost_patches, OUTPUT_DIR)




def gerar_graficos(vari_b, vari_a, veget_b, veget_a, OUTPUT_DIR):
    """Gera gráficos de resultados quantitativos."""
    # 1️⃣ Gráfico de barras da vegetação total
    plt.figure(figsize=(4, 4))
    plt.bar(['Antes', 'Depois'], [veget_b, veget_a], color=['green', 'red'])
    plt.title('Área Vegetada (em pixels)')
    plt.ylabel('Quantidade de pixels')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "grafico_area_vegetacao.png"), dpi=200)
    plt.close()

    # 2️⃣ Histograma do índice VARI
    plt.figure(figsize=(6, 4))
    plt.hist(vari_b.flatten(), bins=50, alpha=0.6, label='Antes', color='green')
    plt.hist(vari_a.flatten(), bins=50, alpha=0.6, label='Depois', color='red')
    plt.xlabel('Índice VARI normalizado')
    plt.ylabel('Frequência de pixels')
    plt.title('Distribuição do Índice VARI')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "histograma_vari.png"), dpi=200)
    plt.close()

    print("[✔] Gráficos salvos em:", OUTPUT_DIR)

def gerar_mapa_sobreposicao(mask_b, mask_a, OUTPUT_DIR):
    """
    Gera mapa de sobreposição das mudanças de vegetação:
    - Verde: vegetação mantida
    - Vermelho: vegetação perdida
    - Azul: vegetação nova
    """
    # Garantir que as máscaras sejam binárias (0/1)
    mask_b = (mask_b > 0).astype(np.uint8)
    mask_a = (mask_a > 0).astype(np.uint8)

    # Criar imagem RGB vazia
    h, w = mask_b.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    # Mantida (antes=1 e depois=1)
    overlay[(mask_b == 1) & (mask_a == 1)] = [0, 255, 0]  # verde
    # Perdida (antes=1 e depois=0)
    overlay[(mask_b == 1) & (mask_a == 0)] = [255, 0, 0]  # vermelho
    # Nova (antes=0 e depois=1)
    overlay[(mask_b == 0) & (mask_a == 1)] = [0, 0, 255]  # azul

    path = os.path.join(OUTPUT_DIR, "mapa_sobreposicao.png")
    cv2.imwrite(path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"[✔] Mapa de sobreposição salvo em: {path}")

def gerar_grafico_fragmentacao(lost_patches, OUTPUT_DIR):
    """Mostra distribuição dos tamanhos dos patches perdidos."""
    if not lost_patches:
        print("[ℹ️] Nenhum patch perdido detectado — gráfico de fragmentação não será gerado.")
        return

    plt.figure(figsize=(6,4))
    plt.hist(lost_patches, bins=30, color='brown', alpha=0.8)
    plt.xlabel("Tamanho dos patches perdidos (pixels)")
    plt.ylabel("Frequência")
    plt.title("Distribuição dos tamanhos dos patches de vegetação perdidos")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "grafico_fragmentacao.png")
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"[✔] Gráfico de fragmentação salvo em: {path}")


if __name__ == "__main__":
    main()
