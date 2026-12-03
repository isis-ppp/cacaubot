# cacaubot

Pipeline de Visão Robótica — Detecção e Classificação de Moniliophthora perniciosa em frutos de cacau.

Etapas:
  (i)   Detecção do fruto: Agrupamento K-Means no espaço CIELAB (canais a*, b*) + filtros de croma e forma.
  (ii)  Segmentação da lesão: Limiar de Otsu interno + contraste relativo de brilho (HSV) + morfologia.
  (iii) Classificação: Cálculo de severidade (%) e limiar de decisão (Saudável vs. Doente).

Estrutura de pastas:
  ~/cacaubot/imagens/dataset_padronizado/doente
  ~/cacaubot/imagens/dataset_padronizado/sadio
  ~/cacaubot/imagens/dataset_3d
  ~/cacaubot/code/pipeline_original_v3

Bibliotecas Python necessárias:
  `opencv-python`
  `numpy`

Resultados Gerados
- Painéis visuais (`.png`): Comparativo lado a lado da detecção do fruto, máscara da lesão e diagnóstico final.
- Relatório (`relatorio_metricas.csv`): Métricas detalhadas de área em pixels e percentual de severidade de cada amostra.

  
