#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║            WHATSAPP TRANSCRIBER ULTIMATE v2.0                                 ║
║                                                                               ║
║  Transcrição em massa otimizada para Apple Silicon M4 Pro                    ║
║  Com fallback inteligente entre Whisper Local e OpenAI API                   ║
║                                                                               ║
║  ✓ Paralelização por arquivo (não por pasta) = máxima velocidade            ║
║  ✓ 6 workers locais + 20 workers API simultâneos                             ║
║  ✓ Checkpoint automático (pode parar e retomar)                              ║
║  ✓ Sem dependências pesadas (Redis, Celery, etc)                             ║
║                                                                               ║
║  Autor: Lucas Alves + Claude Opus 4.5                                         ║
╚═══════════════════════════════════════════════════════════════════════════════╝

USO:
    # Com Whisper local (mais rápido, grátis)
    python3 whatsapp_transcriber_ultimate.py /pasta/whatsapp --local

    # Com OpenAI API (funciona sempre)
    python3 whatsapp_transcriber_ultimate.py /pasta/whatsapp --api-key sk-xxx

    # Híbrido (local + fallback API)
    python3 whatsapp_transcriber_ultimate.py /pasta/whatsapp --api-key sk-xxx --hybrid

INSTALAÇÃO:
    pip install openai tqdm

    # Para Whisper local (10x mais rápido):
    pip install mlx-whisper

    # FFmpeg (conversão de áudio):
    brew install ffmpeg
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable
import threading

# Tentar importar tqdm, senão usar fallback
try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, total=0, desc="", **kwargs):
            self.total = total
            self.n = 0
            self.desc = desc
        def update(self, n=1):
            self.n += n
            print(f"\r{self.desc}: {self.n}/{self.total}", end="", flush=True)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            print()


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO OTIMIZADA PARA M4 PRO 24GB
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    # Diretórios
    source_dir: Path = None
    output_dir: Path = None

    # API OpenAI
    openai_api_key: str = ""
    openai_model: str = "whisper-1"  # $0.006/min

    # Whisper Local
    use_local: bool = True
    local_model: str = "small"  # Melhor custo-benefício para M4 Pro

    # Paralelização otimizada para M4 Pro 24GB
    local_workers: int = 6   # 6 instâncias Whisper small ~12GB RAM
    api_workers: int = 20    # API é I/O bound, pode ser alto

    # Rate limiting
    api_delay: float = 0.1   # 100ms entre chamadas

    # Checkpoint
    checkpoint_file: str = "transcription_checkpoint.json"
    checkpoint_interval: int = 50  # Salvar a cada N transcrições

    # Meses
    MESES = {
        1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
        5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
        9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ESTRUTURAS DE DADOS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AudioFile:
    path: Path
    filename: str
    month_key: str
    size_bytes: int

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)


@dataclass
class TranscriptionResult:
    filename: str
    text: str
    success: bool
    method: str  # "local" ou "api"
    duration_ms: int = 0
    error: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSCRITOR LOCAL (MLX-WHISPER)
# ═══════════════════════════════════════════════════════════════════════════════

class LocalTranscriber:
    """Transcritor usando MLX-Whisper (otimizado para Apple Silicon)."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self, model: str = "small"):
        self.model_name = model
        self.model = None
        self._available = None

    @classmethod
    def get_instance(cls, model: str = "small"):
        """Singleton para evitar carregar modelo múltiplas vezes."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(model)
        return cls._instance

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import mlx_whisper
            self._available = True
        except ImportError:
            self._available = False
        return self._available

    def load_model(self) -> bool:
        if self.model is not None:
            return True
        if not self.is_available():
            return False
        try:
            import mlx_whisper
            # O modelo é carregado automaticamente na primeira chamada
            self.model = mlx_whisper
            return True
        except Exception as e:
            print(f"❌ Erro ao carregar Whisper local: {e}")
            return False

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        start = time.time()
        temp_file = None

        try:
            if not self.load_model():
                return TranscriptionResult(
                    filename=audio_path.name,
                    text="",
                    success=False,
                    method="local",
                    error="Modelo não disponível"
                )

            import mlx_whisper

            # Converter para formato compatível se necessário
            file_to_use = audio_path
            if audio_path.suffix.lower() in ['.opus', '.ogg']:
                temp_file = self._convert_to_wav(audio_path)
                if temp_file:
                    file_to_use = temp_file

            result = mlx_whisper.transcribe(
                str(file_to_use),
                path_or_hf_repo=f"mlx-community/whisper-{self.model_name}-mlx"
            )

            return TranscriptionResult(
                filename=audio_path.name,
                text=result.get("text", "").strip(),
                success=True,
                method="local",
                duration_ms=int((time.time() - start) * 1000)
            )

        except Exception as e:
            return TranscriptionResult(
                filename=audio_path.name,
                text="",
                success=False,
                method="local",
                error=str(e),
                duration_ms=int((time.time() - start) * 1000)
            )
        finally:
            if temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except:
                    pass

    def _convert_to_wav(self, audio_path: Path) -> Optional[Path]:
        try:
            fd, temp_path = tempfile.mkstemp(suffix='.wav')
            os.close(fd)
            temp_path = Path(temp_path)

            subprocess.run(
                ['ffmpeg', '-y', '-i', str(audio_path), '-ar', '16000', '-ac', '1', str(temp_path)],
                capture_output=True,
                timeout=60
            )

            if temp_path.exists() and temp_path.stat().st_size > 0:
                return temp_path
            return None
        except:
            return None


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSCRITOR API (OPENAI)
# ═══════════════════════════════════════════════════════════════════════════════

class APITranscriber:
    """Transcritor usando OpenAI Whisper API."""

    def __init__(self, api_key: str, model: str = "whisper-1"):
        self.api_key = api_key
        self.model = model
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        if self._client is None:
            with self._lock:
                if self._client is None:
                    from openai import OpenAI
                    self._client = OpenAI(api_key=self.api_key)
        return self._client

    def transcribe(self, audio_path: Path, delay: float = 0.1) -> TranscriptionResult:
        start = time.time()
        temp_file = None

        try:
            file_to_use = audio_path

            # API não suporta .opus diretamente
            if audio_path.suffix.lower() == '.opus':
                temp_file = self._convert_to_ogg(audio_path)
                if temp_file:
                    file_to_use = temp_file
                else:
                    return TranscriptionResult(
                        filename=audio_path.name,
                        text="",
                        success=False,
                        method="api",
                        error="Falha na conversão"
                    )

            with open(file_to_use, "rb") as f:
                response = self._get_client().audio.transcriptions.create(
                    model=self.model,
                    file=f,
                    language="pt",
                    response_format="text"
                )

            time.sleep(delay)  # Rate limiting

            return TranscriptionResult(
                filename=audio_path.name,
                text=response.strip(),
                success=True,
                method="api",
                duration_ms=int((time.time() - start) * 1000)
            )

        except Exception as e:
            return TranscriptionResult(
                filename=audio_path.name,
                text="",
                success=False,
                method="api",
                error=str(e),
                duration_ms=int((time.time() - start) * 1000)
            )
        finally:
            if temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except:
                    pass

    def _convert_to_ogg(self, audio_path: Path) -> Optional[Path]:
        try:
            fd, temp_path = tempfile.mkstemp(suffix='.ogg')
            os.close(fd)
            temp_path = Path(temp_path)

            subprocess.run(
                ['ffmpeg', '-y', '-i', str(audio_path), '-c:a', 'libopus', str(temp_path)],
                capture_output=True,
                timeout=60
            )

            if temp_path.exists() and temp_path.stat().st_size > 0:
                return temp_path
            return None
        except:
            return None


# ═══════════════════════════════════════════════════════════════════════════════
# APLICAÇÃO PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

class WhatsAppTranscriberUltimate:
    """Aplicação principal de transcrição em massa."""

    def __init__(self, config: Config):
        self.config = config
        self.local = LocalTranscriber.get_instance(config.local_model) if config.use_local else None
        self.api = APITranscriber(config.openai_api_key) if config.openai_api_key else None

        # Estado
        self.transcriptions: dict[str, str] = {}
        self.month_folders: dict[str, Path] = {}
        self.stats = {
            "total": 0,
            "local_success": 0,
            "api_success": 0,
            "errors": 0,
            "cached": 0
        }

    def run(self):
        """Executa o pipeline completo."""
        print("\n" + "═" * 70)
        print("  🚀 WHATSAPP TRANSCRIBER ULTIMATE v2.0")
        print("═" * 70)

        start_time = time.time()

        # Verificar ferramentas
        if not self._check_dependencies():
            return False

        # 1. Encontrar e dividir conversa
        print("\n📁 [1/5] Localizando conversa principal...")
        main_conv = self._find_main_conversation()
        if not main_conv:
            print("❌ Nenhuma conversa encontrada!")
            return False
        print(f"   ✅ {main_conv.name}")

        # 2. Dividir por meses
        print("\n📅 [2/5] Dividindo por meses...")
        self._split_by_month(main_conv)
        print(f"   ✅ {len(self.month_folders)} meses")

        # 3. Organizar mídia
        print("\n📂 [3/5] Organizando arquivos de mídia...")
        audio_files = self._organize_and_collect_audio()
        self.stats["total"] = len(audio_files)
        print(f"   ✅ {len(audio_files)} áudios encontrados")

        # 4. Carregar checkpoint
        self._load_checkpoint()
        pending = [f for f in audio_files if f.filename not in self.transcriptions]
        self.stats["cached"] = len(audio_files) - len(pending)

        if self.stats["cached"] > 0:
            print(f"   💾 {self.stats['cached']} já transcritos (cache)")

        # 5. Transcrever
        if pending:
            print(f"\n🎤 [4/5] Transcrevendo {len(pending)} áudios...")
            self._transcribe_all(pending)
        else:
            print("\n🎤 [4/5] Todos os áudios já transcritos!")

        # 6. Inserir e combinar
        print("\n📝 [5/5] Gerando arquivos finais...")
        self._insert_and_combine()

        # Relatório
        total_time = time.time() - start_time
        self._print_report(total_time)

        return True

    def _check_dependencies(self) -> bool:
        """Verifica dependências necessárias."""
        # FFmpeg
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        except:
            print("❌ FFmpeg não encontrado! Instale com: brew install ffmpeg")
            return False

        # Verificar se tem algum método de transcrição
        has_local = self.local and self.local.is_available()
        has_api = self.api is not None

        if not has_local and not has_api:
            print("❌ Nenhum método de transcrição disponível!")
            print("   Opções:")
            print("   1. pip install mlx-whisper (local, grátis)")
            print("   2. --api-key sk-xxx (OpenAI, pago)")
            return False

        print(f"   🔧 Whisper Local: {'✅' if has_local else '❌'}")
        print(f"   🔧 OpenAI API: {'✅' if has_api else '❌'}")

        return True

    def _find_main_conversation(self) -> Optional[Path]:
        """Encontra arquivo principal de conversa."""
        for pattern in ["Conversa do WhatsApp*.txt", "WhatsApp Chat*.txt", "*_chat.txt"]:
            files = list(self.config.source_dir.glob(pattern))
            if files:
                return max(files, key=lambda f: f.stat().st_size)

        txt_files = [f for f in self.config.source_dir.glob("*.txt")
                     if f.stat().st_size > 10000]  # > 10KB
        if txt_files:
            return max(txt_files, key=lambda f: f.stat().st_size)
        return None

    def _split_by_month(self, conversation_file: Path):
        """Divide conversa por meses."""
        self.config.output_dir.mkdir(exist_ok=True)

        with open(conversation_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Padrão de data WhatsApp
        date_pattern = re.compile(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})')

        months_data = {}
        current_month = None
        current_lines = []

        for line in content.split('\n'):
            match = date_pattern.match(line)
            if match:
                d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
                if d > 12:
                    d, m = m, d
                if y < 100:
                    y += 2000

                month_key = f"{y}_{m:02d}_{self.config.MESES.get(m, 'Unknown')}"

                if month_key != current_month:
                    if current_month and current_lines:
                        months_data[current_month] = current_lines
                    current_month = month_key
                    current_lines = []

            current_lines.append(line)

        if current_month and current_lines:
            months_data[current_month] = current_lines

        # Criar pastas e salvar
        for month_key, lines in sorted(months_data.items()):
            month_dir = self.config.output_dir / month_key
            month_dir.mkdir(exist_ok=True)

            conv_file = month_dir / f"Conversa_WhatsApp_{month_key}.txt"
            with open(conv_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))

            self.month_folders[month_key] = month_dir

    def _organize_and_collect_audio(self) -> list[AudioFile]:
        """Organiza mídia e coleta arquivos de áudio."""
        audio_files = []
        file_pattern = re.compile(r'(?:PTT|AUD|IMG|VID|DOC)-(\d{8})-WA\d+')

        for file in self.config.source_dir.iterdir():
            if not file.is_file():
                continue

            match = file_pattern.match(file.name)
            if not match:
                continue

            date_str = match.group(1)
            year, month = int(date_str[:4]), int(date_str[4:6])
            month_key = f"{year}_{month:02d}_{self.config.MESES.get(month, 'Unknown')}"

            if month_key in self.month_folders:
                dest = self.month_folders[month_key] / file.name
                if not dest.exists():
                    shutil.copy2(file, dest)

                if file.name.startswith(('PTT-', 'AUD-')):
                    audio_files.append(AudioFile(
                        path=dest,
                        filename=file.name,
                        month_key=month_key,
                        size_bytes=file.stat().st_size
                    ))

        return sorted(audio_files, key=lambda f: f.filename)

    def _load_checkpoint(self):
        """Carrega checkpoint se existir."""
        checkpoint = self.config.output_dir / self.config.checkpoint_file
        if checkpoint.exists():
            try:
                with open(checkpoint, 'r') as f:
                    data = json.load(f)
                    self.transcriptions = {
                        k: v for k, v in data.items()
                        if not v.startswith("[Erro")
                    }
            except:
                pass

    def _save_checkpoint(self):
        """Salva checkpoint."""
        checkpoint = self.config.output_dir / self.config.checkpoint_file
        with open(checkpoint, 'w', encoding='utf-8') as f:
            json.dump(self.transcriptions, f, ensure_ascii=False, indent=2)

    def _transcribe_all(self, audio_files: list[AudioFile]):
        """Transcreve todos os áudios em paralelo."""
        has_local = self.local and self.local.is_available()
        has_api = self.api is not None

        # Decidir estratégia
        if has_local and has_api:
            # Híbrido: local com fallback API
            self._transcribe_hybrid(audio_files)
        elif has_local:
            # Apenas local
            self._transcribe_local_only(audio_files)
        else:
            # Apenas API
            self._transcribe_api_only(audio_files)

    def _transcribe_hybrid(self, audio_files: list[AudioFile]):
        """Transcrição híbrida: local primeiro, API como fallback."""
        count = 0

        with tqdm(total=len(audio_files), desc="   Transcrevendo") as pbar:
            # Processar com local workers
            with ThreadPoolExecutor(max_workers=self.config.local_workers) as executor:
                futures = {
                    executor.submit(self._transcribe_single_hybrid, f): f
                    for f in audio_files
                }

                for future in as_completed(futures):
                    result = future.result()
                    self.transcriptions[result.filename] = result.text if result.success else f"[Erro: {result.error}]"

                    if result.success:
                        if result.method == "local":
                            self.stats["local_success"] += 1
                        else:
                            self.stats["api_success"] += 1
                    else:
                        self.stats["errors"] += 1

                    pbar.update(1)
                    count += 1

                    if count % self.config.checkpoint_interval == 0:
                        self._save_checkpoint()

        self._save_checkpoint()

    def _transcribe_single_hybrid(self, audio_file: AudioFile) -> TranscriptionResult:
        """Transcreve um arquivo: tenta local, fallback para API."""
        # Tentar local primeiro
        if self.local:
            result = self.local.transcribe(audio_file.path)
            if result.success:
                return result

        # Fallback para API
        if self.api:
            return self.api.transcribe(audio_file.path, self.config.api_delay)

        return TranscriptionResult(
            filename=audio_file.filename,
            text="",
            success=False,
            method="none",
            error="Nenhum método disponível"
        )

    def _transcribe_local_only(self, audio_files: list[AudioFile]):
        """Transcrição apenas local."""
        count = 0

        with tqdm(total=len(audio_files), desc="   Transcrevendo (local)") as pbar:
            with ThreadPoolExecutor(max_workers=self.config.local_workers) as executor:
                futures = {
                    executor.submit(self.local.transcribe, f.path): f
                    for f in audio_files
                }

                for future in as_completed(futures):
                    result = future.result()
                    self.transcriptions[result.filename] = result.text if result.success else f"[Erro: {result.error}]"

                    if result.success:
                        self.stats["local_success"] += 1
                    else:
                        self.stats["errors"] += 1

                    pbar.update(1)
                    count += 1

                    if count % self.config.checkpoint_interval == 0:
                        self._save_checkpoint()

        self._save_checkpoint()

    def _transcribe_api_only(self, audio_files: list[AudioFile]):
        """Transcrição apenas API."""
        count = 0

        with tqdm(total=len(audio_files), desc="   Transcrevendo (API)") as pbar:
            with ThreadPoolExecutor(max_workers=self.config.api_workers) as executor:
                futures = {
                    executor.submit(self.api.transcribe, f.path, self.config.api_delay): f
                    for f in audio_files
                }

                for future in as_completed(futures):
                    result = future.result()
                    self.transcriptions[result.filename] = result.text if result.success else f"[Erro: {result.error}]"

                    if result.success:
                        self.stats["api_success"] += 1
                    else:
                        self.stats["errors"] += 1

                    pbar.update(1)
                    count += 1

                    if count % self.config.checkpoint_interval == 0:
                        self._save_checkpoint()

        self._save_checkpoint()

    def _insert_and_combine(self):
        """Insere transcrições e combina em arquivo único."""
        final_content = []
        final_content.append("# CONVERSA COMPLETA - WhatsApp")
        final_content.append(f"# Gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        final_content.append(f"# Total de meses: {len(self.month_folders)}")
        final_content.append("")
        final_content.append("═" * 70)

        for month_key in sorted(self.month_folders.keys()):
            month_dir = self.month_folders[month_key]
            conv_file = month_dir / f"Conversa_WhatsApp_{month_key}.txt"

            if not conv_file.exists():
                continue

            with open(conv_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Inserir transcrições
            lines = content.split('\n')
            new_lines = []

            for line in lines:
                new_lines.append(line)

                match = re.search(
                    r'((?:PTT|AUD)-\d{8}-WA\d+\.[a-zA-Z0-9]+)\s*\(arquivo anexado\)',
                    line
                )
                if match:
                    filename = match.group(1)
                    if filename in self.transcriptions:
                        text = self.transcriptions[filename]
                        if not text.startswith("[Erro"):
                            new_lines.append(f'    📝 Transcrição: "{text}"')

            # Salvar arquivo mensal com transcrições
            output_file = month_dir / f"Conversa_WhatsApp_{month_key}_COM_TRANSCRICOES.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(new_lines))

            # Adicionar ao arquivo combinado
            final_content.append("")
            final_content.append("═" * 70)
            final_content.append(f"                         {month_key}")
            final_content.append("═" * 70)
            final_content.append("")
            final_content.extend(new_lines)

        # Salvar arquivo final
        final_file = self.config.source_dir / "Conversa_Completa_COM_TRANSCRICOES.txt"
        with open(final_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(final_content))

        print(f"   ✅ Arquivo final: {final_file}")

    def _print_report(self, total_time: float):
        """Imprime relatório final."""
        print("\n" + "═" * 70)
        print("  📊 RELATÓRIO FINAL")
        print("═" * 70)
        print(f"""
   📁 Meses processados:    {len(self.month_folders)}
   🎤 Total de áudios:      {self.stats['total']}
   💾 Cache (já feitos):    {self.stats['cached']}
   ✅ Transcritos (local):  {self.stats['local_success']}
   ✅ Transcritos (API):    {self.stats['api_success']}
   ❌ Erros:                {self.stats['errors']}
   ⏱️  Tempo total:         {total_time:.1f} segundos
""")
        print("═" * 70)
        print("  ✅ CONCLUÍDO!")
        print("═" * 70 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# PONTO DE ENTRADA
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="WhatsApp Transcriber Ultimate - Transcrição em massa otimizada"
    )
    parser.add_argument("source_dir", help="Pasta com conversa WhatsApp e mídia")
    parser.add_argument("--api-key", help="Chave OpenAI API (opcional)")
    parser.add_argument("--local", action="store_true", help="Forçar uso de Whisper local")
    parser.add_argument("--api-only", action="store_true", help="Usar apenas API")
    parser.add_argument("--hybrid", action="store_true", help="Local + fallback API")
    parser.add_argument("--model", default="small", help="Modelo Whisper local (tiny/small/medium/large)")
    parser.add_argument("--workers", type=int, default=6, help="Workers locais (padrão: 6)")

    args = parser.parse_args()

    # Configurar
    config = Config()
    config.source_dir = Path(args.source_dir)
    config.output_dir = config.source_dir / "Conversa_Organizada"

    if args.api_key:
        config.openai_api_key = args.api_key
    elif os.environ.get("OPENAI_API_KEY"):
        config.openai_api_key = os.environ["OPENAI_API_KEY"]

    if args.api_only:
        config.use_local = False

    config.local_model = args.model
    config.local_workers = args.workers

    # Executar
    app = WhatsAppTranscriberUltimate(config)
    success = app.run()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
