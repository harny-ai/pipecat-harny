#
# A voice bot that remembers each caller with Harny, with free local speech.
# Speech to text: Whisper (faster-whisper, on this machine). Text to speech: Kokoro (on this machine).
# Language model: Claude (Anthropic). Install:
#   uv add "pipecat-harny" "pipecat-ai[anthropic,whisper,kokoro,silero,webrtc]"
# Run with: uv run harny_memory_local.py   (needs HARNY_API_KEY and ANTHROPIC_API_KEY in .env)
#

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_harny import HarnyMemoryService

load_dotenv(override=True)

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, "
    "so avoid emojis and formatting. Use what you remember about the person when it helps. "
    "Answer in two or three short sentences."
)

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


def build_pipeline(transport: BaseTransport, user_id: str, extra_after_tts=None, extra_after_stt=None):
    """The same pipeline as harny_memory.py with local Whisper and Kokoro and Claude."""
    stt = WhisperSTTService(settings=WhisperSTTService.Settings(model="small"), compute_type="int8")
    tts = KokoroTTSService(settings=KokoroTTSService.Settings(voice="af_heart"))
    llm = AnthropicLLMService(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        settings=AnthropicLLMService.Settings(
            model="claude-haiku-5-5",
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )

    # `user_id` is YOUR id for the caller. The key is read from HARNY_API_KEY.
    memory = HarnyMemoryService(user=user_id)

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            *(extra_after_stt or []),
            user_aggregator,
            memory,  # recalls dated facts before the LLM answers; saves what the caller said
            llm,
            tts,
            transport.output(),
            *(extra_after_tts or []),
            assistant_aggregator,
        ]
    )
    return pipeline, context


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")
    pipeline, context = build_pipeline(transport, user_id="nadia")

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        context.add_message({"role": "developer", "content": "Please greet the caller."})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
