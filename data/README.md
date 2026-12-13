# data/

Esta pasta não é versionada (só este README). Os dados são baixados por script.

## Bank Marketing (UCI)

- Fonte: <https://archive.ics.uci.edu/dataset/222/bank+marketing>
- Arquivo usado: `bank-additional-full.csv` (41.188 linhas + cabeçalho, separador `;`)
- Licença: CC BY 4.0
- Citação: Moro, S., Rita, P. & Cortez, P. (2014). *Bank Marketing* [Dataset].
  UCI Machine Learning Repository. <https://doi.org/10.24432/C5K306>

## Como baixar

Na raiz do projeto (`D:\devpedro\datasentry`), com o venv ativo:

```powershell
python -m datasentry.data.download
```

O CSV é salvo em `data/raw/bank-additional-full.csv`. O script confere o SHA-256
do arquivo e falha se ele não for o esperado. Para baixar de novo:
`python -m datasentry.data.download --force`.

## Cuidados com os dados

- **`duration`** precisa ser removida antes do treino: ela só é conhecida depois
  da ligação, e isso causa vazamento de dados (a própria UCI documenta isso).
- **`pdays = 999`** significa "nunca contatado", não 999 dias.
