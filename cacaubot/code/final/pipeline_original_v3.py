"""
Pipeline de Visão Robótica (CacauBot) — Detecção e Classificação de Moniliophthora perniciosa.

Etapas:
  (i)   Detecção do fruto: Agrupamento K-Means no espaço CIELAB (canais a*, b*) + filtros de croma e forma.
  (ii)  Segmentação da lesão: Limiar de Otsu interno + contraste relativo de brilho (HSV) + morfologia.
  (iii) Classificação: Cálculo de severidade (%) e limiar de decisão (Saudável vs. Doente).
"""

import csv
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


# PARÂMETROS E CONSTANTES DO PIPELINE

EXTENSOES_VALIDAS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
CLASSES = ("doente", "sadio")

# Etapa (i) — Detecção do fruto (K-Means CIELAB em resolução cheia)
K_CLUSTERS = 4
SEED_KMEANS = 42

# Etapa (ii) — Segmentação da lesão
AREA_MIN_LESAO = 650
LARGURA_MIN_LESAO = 10.0

# Etapa (iii) — Classificação
LIMIAR_SEVERIDADE = 5.0  # Percentual (%) mínimo de necrose para classificar como DOENTE

# Cores (BGR) e tipografia para visualização
COR_AZUL = (255, 0, 0)
COR_VERMELHO = (0, 0, 255)
COR_VERDE = (0, 255, 0)
COR_AMARELO = (0, 255, 255)
FONTE = cv2.FONT_HERSHEY_SIMPLEX


def kernel_elipse(tamanho: int) -> np.ndarray:
    """Retorna um elemento estruturante elíptico."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamanho, tamanho))


# ETAPA (i): DETECÇÃO DO FRUTO VIA K-MEANS (CIELAB) + FILTRO DE FORMA E CROMA

def detectar_e_localizar_fruto_kmeans(img: np.ndarray, k: int = K_CLUSTERS):
    """Isola o fruto principal da cena e retorna sua máscara binária e bounding box."""
    h, w = img.shape[:2]

    # 1. Ignora bordas magenta (B > 200, G < 60, R > 200)
    mask_valida = ~((img[:, :, 0] > 200) & (img[:, :, 1] < 60) & (img[:, :, 2] > 200))
    mask_valida_u8 = mask_valida.astype(np.uint8) * 255

    ys_val, xs_val = np.where(mask_valida)
    if xs_val.size == 0:
        return np.zeros((h, w), dtype=np.uint8), None

    x_min_val, x_max_val = int(xs_val.min()), int(xs_val.max())
    y_min_val, y_max_val = int(ys_val.min()), int(ys_val.max())

    # 2. Executa o K-Means diretamente na resolução da imagem 
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (9, 9), 0), cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    ab_validos = np.column_stack((a_ch[mask_valida], b_ch[mask_valida])).astype(np.float32)

    if len(ab_validos) < k * 10:
        return np.zeros((h, w), dtype=np.uint8), None

    cv2.setRNGSeed(SEED_KMEANS)
    criterios = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.5)
    _, labels, _ = cv2.kmeans(ab_validos, k, None, criterios, 2, cv2.KMEANS_PP_CENTERS)

    mapa_clusters = np.full((h, w), -1, dtype=np.int16)
    mapa_clusters[mask_valida] = labels.flatten()

    # 3. Extrai estatísticas cromáticas (L*, a*, C*) por cluster
    stats_clusters = {}
    for cid in range(k):
        regiao = mapa_clusters == cid
        if np.any(regiao):
            a_med = float(np.mean(a_ch[regiao]))
            b_med = float(np.mean(b_ch[regiao]))
            stats_clusters[cid] = {
                "l": float(np.mean(l_ch[regiao])),
                "a": a_med,
                "croma": float(np.hypot(a_med - 128.0, b_med - 128.0)),
            }

    area_util = max(1, cv2.countNonZero(mask_valida_u8))
    centro_img = np.array([w / 2.0, h / 2.0])

    melhor_hull = None
    melhor_score = 0.0
    candidatos_reserva = []

    k_open = kernel_elipse(9)
    k_close = kernel_elipse(11)

    # 4. Filtra clusters com pigmentação típica de fruto e avalia geometria dos blobs
    for cid, st in stats_clusters.items():
        eh_claro_medio = (st["l"] >= 70.0) and (st["croma"] >= 9.0)
        eh_vermelho_escuro = (st["l"] >= 45.0) and (st["a"] >= 138.0) and (st["croma"] >= 12.0)
        if not (eh_claro_medio or eh_vermelho_escuro):
            continue

        mask_cid = np.uint8(mapa_clusters == cid) * 255
        mask_cid = cv2.morphologyEx(mask_cid, cv2.MORPH_OPEN, k_open)
        mask_cid = cv2.morphologyEx(mask_cid, cv2.MORPH_CLOSE, k_close)

        cnts, _ = cv2.findContours(mask_cid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        peso_croma = min(1.6, max(0.65, st["croma"] / 22.0))

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 0.015 * area_util:
                continue

            hull = cv2.convexHull(cnt)
            area_hull = cv2.contourArea(hull)
            momentos = cv2.moments(hull)
            if area_hull == 0 or momentos["m00"] == 0:
                continue

            solidez = area / float(area_hull)
            cx = momentos["m10"] / momentos["m00"]
            cy = momentos["m01"] / momentos["m00"]
            dist_centro = np.linalg.norm(np.array([cx, cy]) - centro_img)
            peso_central = max(0.15, 1.0 - (dist_centro / (0.75 * w)))

            bx, by, bw, bh = cv2.boundingRect(hull)
            razao_hw = bh / float(max(1, bw))

            # Penaliza elementos que encostam em múltiplas bordas (troncos/folhagens)
            bordas_tocadas = sum([
                bx <= x_min_val + 4,
                by <= y_min_val + 4,
                (bx + bw) >= x_max_val - 4,
                (by + bh) >= y_max_val - 4,
            ])
            peso_borda = 0.35 if bordas_tocadas >= 2 else (0.85 if bordas_tocadas == 1 else 1.0)

            score_base = area * (peso_central ** 1.5) * peso_borda * peso_croma
            candidatos_reserva.append((score_base, hull))

            porte_ok = (area <= 0.58 * area_util) and (area_hull <= 0.65 * area_util)
            forma_ok = (solidez >= 0.48) and (0.40 <= razao_hw <= 3.8)
            if porte_ok and forma_ok:
                score = area * (solidez ** 1.3) * (peso_central ** 1.8) * peso_borda * peso_croma
                if score > melhor_score:
                    melhor_score = score
                    melhor_hull = hull

    if melhor_hull is None and candidatos_reserva:
        melhor_hull = max(candidatos_reserva, key=lambda item: item[0])[1]

    mask_fruto = np.zeros((h, w), dtype=np.uint8)
    bbox_fruto = None
    if melhor_hull is not None:
        cv2.drawContours(mask_fruto, [melhor_hull], -1, 255, -1)
        mask_fruto = cv2.bitwise_and(mask_fruto, mask_valida_u8)
        bbox_fruto = cv2.boundingRect(melhor_hull)

    return mask_fruto, bbox_fruto



# ETAPA (ii): SEGMENTAÇÃO DA LESÃO (OTSU + CONTRASTE RELATIVO + MORFOLOGIA)

def segmentar_lesao(img: np.ndarray, mask_fruto: np.ndarray, area_minima: int = AREA_MIN_LESAO):
    """Segmenta regiões necróticas no interior do fruto isolado."""
    if cv2.countNonZero(mask_fruto) == 0:
        return np.zeros_like(mask_fruto), []

    # 1. Erosão de borda para ignorar sombras na curvatura externa do fruto
    mask_interior = cv2.erode(mask_fruto, kernel_elipse(15), iterations=1)
    if cv2.countNonZero(mask_interior) == 0:
        mask_interior = mask_fruto

    interior_bool = mask_interior > 0

    # 2. Suavização Gaussiana para atenuar ranhuras naturais da casca
    blur_bgr = cv2.GaussianBlur(img, (9, 9), 0)
    gray = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2GRAY)
    _, s_ch, v_ch = cv2.split(cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2HSV))

    # 3. Limiar de Otsu restrito aos pixels internos do fruto
    limiar_otsu, _ = cv2.threshold(gray[interior_bool], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, mask_otsu = cv2.threshold(gray, limiar_otsu, 255, cv2.THRESH_BINARY_INV)

    # 4. Trava relativa de brilho (percentil 75) + baixa saturação
    v_sadio = float(np.percentile(v_ch[interior_bool], 75))
    limiar_v = min(95.0, max(55.0, v_sadio - 45.0))
    mask_escura = np.where((v_ch <= limiar_v) & (s_ch <= 140), 255, 0).astype(np.uint8)

    mask_lesao = cv2.bitwise_and(mask_otsu, mask_escura)
    mask_lesao = cv2.bitwise_and(mask_lesao, mask_interior)

    # 5. Limpeza morfológica e filtro geométrico contra sulcos estreitos
    mask_lesao = cv2.morphologyEx(mask_lesao, cv2.MORPH_OPEN, kernel_elipse(5))
    mask_lesao = cv2.morphologyEx(mask_lesao, cv2.MORPH_CLOSE, kernel_elipse(9))

    contornos, _ = cv2.findContours(mask_lesao, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes_lesoes = []
    mask_filtrada = np.zeros_like(mask_lesao)

    for cnt in contornos:
        if cv2.contourArea(cnt) <= area_minima:
            continue
        _, (lado1, lado2), _ = cv2.minAreaRect(cnt)
        if min(lado1, lado2) < LARGURA_MIN_LESAO:
            continue
        bboxes_lesoes.append(cv2.boundingRect(cnt))
        cv2.drawContours(mask_filtrada, [cnt], -1, 255, -1)

    return mask_filtrada, bboxes_lesoes



# ETAPA (iii): CLASSIFICAÇÃO (SAUDÁVEL VS. DOENTE)

def classificar_fruto(
    mask_fruto: np.ndarray, mask_lesao: np.ndarray, limiar_severidade: float = LIMIAR_SEVERIDADE
):
    """Calcula a severidade (%) e classifica o fruto."""
    area_fruto = cv2.countNonZero(mask_fruto)
    area_lesao = cv2.countNonZero(mask_lesao)

    if area_fruto == 0:
        return "INDETERMINADO", 0.0, area_fruto, area_lesao

    severidade = (area_lesao / area_fruto) * 100.0
    classe = "DOENTE" if severidade >= limiar_severidade else "SAUDAVEL"
    return classe, severidade, area_fruto, area_lesao



# UTILITÁRIOS DE EXECUÇÃO E EXPORTAÇÃO

def carregar_dataset(base_dir: Path) -> list[tuple[Path, str]]:
    """Lista pares (caminho_imagem, rotulo_real) nas pastas doente/ e sadio/."""
    dataset = []
    for classe in CLASSES:
        pasta_classe = base_dir / classe
        if pasta_classe.is_dir():
            for arq in sorted(pasta_classe.iterdir()):
                if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS:
                    dataset.append((arq, classe.upper()))
    return dataset


def abrir_pasta(caminho: Path) -> None:
    """Abre o diretório de resultados no gerenciador de arquivos do sistema."""
    sistema = platform.system()
    try:
        if sistema == "Darwin":
            subprocess.run(["open", str(caminho)], check=False)
        elif sistema == "Windows":
            subprocess.run(["explorer", str(caminho)], check=False)
        elif sistema == "Linux":
            subprocess.run(["xdg-open", str(caminho)], check=False)
    except OSError:
        pass


def main() -> None:
    raiz_projeto = Path(__file__).resolve().parents[2]
    base_dir = raiz_projeto / "imagens" / "dataset_padronizado"
    pasta_saida = raiz_projeto / "resultados_pipeline_v3"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    dataset = carregar_dataset(base_dir)
    if not dataset:
        print(f"Erro: Nenhuma imagem encontrada em {base_dir}")
        sys.exit(1)

    print(f"\n=== PIPELINE K-MEANS LAB — CACAUBOT ({len(dataset)} imagens) ===")
    print("-" * 82)
    print(f"{'ID':<4} | {'ARQUIVO':<18} | {'REAL':<7} | {'PREDITO':<13} | {'SEVERIDADE':<10} | {'STATUS'}")
    print("-" * 82)

    tp = tn = fp = fn = 0
    linhas_csv = []

    for idx, (caminho_img, rotulo_real) in enumerate(dataset, 1):
        img = cv2.imread(str(caminho_img))
        if img is None:
            continue

        # Lê diretamente na resolução já padronizada (500x500)
        mask_fruto, bbox_fruto = detectar_e_localizar_fruto_kmeans(img)
        mask_lesao, bboxes_lesoes = segmentar_lesao(img, mask_fruto)
        classe_predita, severidade, area_fruto, area_lesao = classificar_fruto(mask_fruto, mask_lesao)

        # Avaliação da predição
        real_doente = rotulo_real == "DOENTE"
        if classe_predita == "INDETERMINADO":
            status = "INDETERMINADO"
        elif real_doente and classe_predita == "DOENTE":
            tp += 1
            status = "ACERTO"
        elif not real_doente and classe_predita == "SAUDAVEL":
            tn += 1
            status = "ACERTO"
        elif not real_doente and classe_predita == "DOENTE":
            fp += 1
            status = "ERRO (FP)"
        else:
            fn += 1
            status = "ERRO (FN)"

        # Montagem do painel visual (Etapa i | Etapa ii | Etapa iii)
        vis_etapa1 = img.copy()
        if bbox_fruto:
            fx, fy, fw, fh = bbox_fruto
            cv2.rectangle(vis_etapa1, (fx, fy), (fx + fw, fy + fh), COR_AZUL, 2)
            cv2.putText(vis_etapa1, "Fruto (K-Means)", (fx, max(fy - 10, 20)), FONTE, 0.6, COR_AZUL, 2)

        vis_etapa2 = cv2.cvtColor(mask_lesao, cv2.COLOR_GRAY2BGR)
        cv2.putText(vis_etapa2, "(ii) Segmentacao da Lesao", (10, 30), FONTE, 0.6, COR_AMARELO, 2)

        vis_final = img.copy()
        for lx, ly, lw, lh in bboxes_lesoes:
            cv2.rectangle(vis_final, (lx, ly), (lx + lw, ly + lh), COR_VERMELHO, 2)
            cv2.putText(vis_final, "Necrose", (lx, max(ly - 8, 20)), FONTE, 0.5, COR_VERMELHO, 2)

        cor_status = COR_VERMELHO if classe_predita == "DOENTE" else COR_VERDE
        cv2.putText(
            vis_final,
            f"Real: {rotulo_real} | Pred: {classe_predita} ({severidade:.1f}%)",
            (10, 30),
            FONTE,
            0.58,
            cor_status,
            2,
        )

        painel = np.hstack([vis_etapa1, vis_etapa2, vis_final])
        cv2.imwrite(str(pasta_saida / f"{rotulo_real}_{caminho_img.stem}.png"), painel)

        linhas_csv.append([
            caminho_img.name, rotulo_real, classe_predita, status,
            area_fruto, area_lesao, f"{severidade:.2f}",
        ])
        print(f"{idx:02d}   | {caminho_img.name:<18} | {rotulo_real:<7} | {classe_predita:<13} | {severidade:6.2f}%    | {status}")

    # Exportação do relatório CSV
    caminho_csv = pasta_saida / "relatorio_metricas.csv"
    with caminho_csv.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Arquivo", "Classe_Real", "Classe_Predita", "Status",
            "Area_Fruto_px", "Area_Lesao_px", "Severidade_%",
        ])
        writer.writerows(linhas_csv)

    # Resumo quantitativo
    total = len(linhas_csv)
    acertos = tp + tn
    acuracia = (acertos / total) * 100.0 if total > 0 else 0.0
    precisao = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0

    print("-" * 82)
    print("\n=== RESUMO QUANTITATIVO ===")
    print(f"Acurácia Geral:         {acertos}/{total} ({acuracia:.1f}%)")
    print(f"Precisão (Doente):      {precisao:.1f}%")
    print(f"Recall / Sensibilidade: {recall:.1f}%")
    print(f"Matriz de Confusão:     TP={tp} | TN={tn} | FP={fp} | FN={fn}")
    print(f"\nImagens e CSV salvos em:\n{pasta_saida}")

    abrir_pasta(pasta_saida)


if __name__ == "__main__":
    main()
