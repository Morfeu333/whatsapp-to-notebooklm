# Exemplos

Esta pasta contem exemplos da estrutura de entrada e saida.

## Estrutura de Entrada

```
sua_conversa/
├── Conversa do WhatsApp com Fulano.txt   # Arquivo exportado do WhatsApp
├── PTT-20250101-WA0001.opus              # Audios
├── PTT-20250101-WA0002.opus
├── IMG-20250101-WA0001.jpg               # Imagens
└── VID-20250101-WA0001.mp4               # Videos
```

## Estrutura de Saida

```
sua_conversa/
└── Conversa_Organizada/
    ├── 2025_01_Janeiro/
    │   ├── Conversa_WhatsApp_2025_01_Janeiro.txt  # Com transcricoes inseridas
    │   ├── PTT-20250101-WA0001.opus
    │   ├── PTT-20250101-WA0002.opus
    │   └── transcriptions_cache_v2.json           # Cache de transcricoes
    ├── 2025_02_Fevereiro/
    │   └── ...
    └── Conversa_Completa_Com_Transcricoes.txt     # Arquivo final combinado
```

## Formato da Transcricao

Cada audio tem sua transcricao inserida logo abaixo:

```
01/01/2025, 10:35 - Joao Silva: PTT-20250101-WA0001.opus (arquivo anexado)

[TRANSCRICAO]: Oi Maria, tudo bem? Feliz ano novo!
```
