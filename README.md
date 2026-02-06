# WhatsApp to NotebookLM

Ferramenta automatizada para transcrever conversas do WhatsApp com arquivos de audio e preparar para uso no Google NotebookLM.

## Funcionalidades

- Divide conversas por mes automaticamente
- Organiza arquivos de midia (PTT, AUD, IMG, VID, DOC) nas pastas correspondentes
- Transcreve audios usando Whisper (local MLX ou OpenAI API)
- Insere transcricoes abaixo de cada referencia de audio
- Combina tudo em um arquivo final otimizado para NotebookLM

## Requisitos

- Python 3.10+
- FFmpeg (para conversao de audio)
- macOS com Apple Silicon (para Whisper local) ou qualquer SO (para API)

## Instalacao

```bash
# Clonar repositorio
git clone https://github.com/morfeu333/whatsapp-to-notebooklm.git
cd whatsapp-to-notebooklm

# Instalar dependencias
pip install -r requirements.txt

# FFmpeg (macOS)
brew install ffmpeg

# Opcional: Whisper local para Apple Silicon (10x mais rapido)
pip install mlx-whisper
```

## Uso

### Preparar Conversa do WhatsApp

1. No WhatsApp, abra a conversa
2. Menu > Mais > Exportar conversa > Incluir midia
3. Descompacte o arquivo ZIP

### Executar Transcricao

```bash
# Com OpenAI API
python whatsapp_transcriber_ultimate.py /caminho/para/conversa --api-key sk-xxx

# Com Whisper local (Apple Silicon - mais rapido)
python whatsapp_transcriber_ultimate.py /caminho/para/conversa --local

# Hibrido (local + fallback API)
python whatsapp_transcriber_ultimate.py /caminho/para/conversa --api-key sk-xxx --hybrid
```

### Opcoes Avancadas

```bash
--model tiny|small|medium|large  # Modelo Whisper local (padrao: small)
--workers N                       # Numero de workers paralelos (padrao: 6)
--api-only                        # Usar apenas API (sem local)
```

## Estrutura de Saida

```
Conversa_Organizada/
├── 2025_01_Janeiro/
│   ├── Conversa_WhatsApp_2025_01_Janeiro.txt
│   ├── PTT-20250101-WA0001.opus
│   └── ...
├── 2025_02_Fevereiro/
│   └── ...
└── Conversa_Completa_Com_Transcricoes.txt  # Arquivo final
```

## Performance

Testado com conversa de 2,422 audios (14 meses):

| Metodo | Tempo | Custo |
|--------|-------|-------|
| API OpenAI | ~45 min | ~$15 |
| MLX Local (M4 Pro) | ~15 min | Gratis |
| Hibrido | ~20 min | Minimo |

## Scripts Incluidos

| Arquivo | Descricao |
|---------|-----------|
| `whatsapp_transcriber_ultimate.py` | Versao completa com todas as funcionalidades |
| `whatsapp_transcriber_pro.py` | Versao intermediaria |
| `transcribe_folder.py` | Transcreve pasta individual |
| `transcribe_v2.py` | Versao com conversao opus->ogg |

## Uso com NotebookLM

1. Acesse [NotebookLM](https://notebooklm.google.com)
2. Crie novo notebook
3. Adicione fonte > Upload
4. Selecione `Conversa_Completa_Com_Transcricoes.txt`
5. Pronto! Pode fazer perguntas sobre a conversa

## Licenca

MIT License

## Autor

Lucas Alves + Claude Opus 4.5
