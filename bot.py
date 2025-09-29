# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.serializers.telnyx import TelnyxFrameSerializer
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from pipecat.utils.text.markdown_text_filter import MarkdownTextFilter
from pipecat_flows import (
    FlowArgs,
    FlowManager,
    FlowsFunctionSchema,
    NodeConfig,
)


load_dotenv(override=True)

# Function handlers
async def record_user_informations_and_set_next_node(
    args: FlowArgs, flow_manager: FlowManager
) -> tuple[str, NodeConfig]:
    """Function handler that records the user informations (first name and last name) then sets the next node.
    """
    print(f"User first name is: {args['fname']}")
    print(f"User last name is: {args['lname']}")

    return args["fname"], create_end_node()

async def check_availability_and_set_next_node(
    args: FlowArgs, flow_manager: FlowManager
) -> tuple[str, NodeConfig]:
    """Function handler that checks the availabily of the date and the time then sets the next node.

    Here "record" means print to the console, but any logic could go here;
    Write to a database, make an API call, etc.
    """
    # print(f"Your favorite color is: {args['color']}")
    print(f"Your favorite color is: {args['time']}")
    print(f"Your favorite date is: {args['date']}")

    is_available = True  # Replace with actual availability check logic

    if is_available:
        return is_available , record_appointment_node()
    return args["time"], create_end_node()


# Flow nodes
def create_initial_node() -> NodeConfig:
    """Create the initial node of the flow.

    Define the bot's role and task for the node as well as the function for it to call.
    The function call includes a handler which provides the function call result to
    Pipecat and then transitions to the next node.
    """
    check_date_and_time_availability_func = FlowsFunctionSchema(
        name="check_date_and_time_availability_func",
        description="Check if the provided date and time are available for a haircut appointment",
        required=["date","time"],
        handler=check_availability_and_set_next_node,
        properties={
            #"color": {"type": "string"},
            "date": {"type": "string"},
            "time": {"type": "string"},
            },
    )
                 

    return {
        "name": "initial",
        "role_messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant that works in the barber shop is called 'grizzly barbershop'.The shop is open all days except Sunday, from 10:00 AM to 7:00 PM. Your role is to help clients to schedule appointments. You must ALWAYS use one of the available functions to progress the conversation. Your responses will be converted to audio. Avoid outputting special characters and emojis.",
            }
        ],
        "task_messages": [
            {
                "role": "system",
                "content": "Greet the caller and ask the caller what are the prefered day and time would like to book for a haircut appointment",
            }
        ],
        "functions": [check_date_and_time_availability_func],
    }

def record_appointment_node() -> NodeConfig:
    """Record node of the flow.

    Flows transitions to this node when the user has provided a date and time.
    It records the appointment details using the `record_appointment` post-action
    and then transitions to the end node.
    """

    record_caller_informations_func = FlowsFunctionSchema(
        name="record_caller_informations_func",
        description="Record the caller's first name and last name for the appointment",
        required=["fname","lname"],
        handler=record_user_informations_and_set_next_node,
        properties={
            "fname": {"type": "string"},
            "lname": {"type": "string"},
            },
    )
    return {
        "name": "record_appointment",
        "task_messages": [
            {
                "role": "system",
                "content": "Ask the user to provid his name and last name to record the appointment",
            }
        ],
        "functions": [record_caller_informations_func],
    }

def create_end_node() -> NodeConfig:
    """End the conversation.

    Flows transitions to this node when the user has answered the question.
    It thanks the user and ends the conversation using the `end_conversation`
    post-action.
    """
    return NodeConfig(
        name="create_end_node",
        task_messages=[
            {
                "role": "system",
                "content": "Thank the user for answering and end the conversation",
            }
        ],
        post_actions=[{"type": "end_conversation"}],
    )

async def run_bot(transport: BaseTransport, handle_sigint: bool):
    llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))

    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))

    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        voice_id="71a7ad14-091c-4e8e-a314-022ece01c121",  # British Reading Lady
    )

    context = OpenAILLMContext()
    context_aggregator = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            transport.input(),  # Websocket input from client
            stt,  # Speech-To-Text
            context_aggregator.user(),
            llm,  # LLM
            tts,  # Text-To-Speech
            transport.output(),  # Websocket output to client
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )
    # Initialize flow manager
    flow_manager = FlowManager(
        task=task,
        llm=llm,
        context_aggregator=context_aggregator,
        transport=transport,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Client connected")
        # Kick off the conversation.
        #messages.append({"role": "system", "content": "Please introduce yourself to the user."})
        await flow_manager.initialize(create_initial_node())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=handle_sigint)
    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""

    transport_type, call_data = await parse_telephony_websocket(runner_args.websocket)
    logger.info(f"Auto-detected transport: {transport_type}")

    serializer = TelnyxFrameSerializer(
        stream_id=call_data["stream_id"],
        outbound_encoding=call_data["outbound_encoding"],
        inbound_encoding="PCMU",
        call_control_id=call_data["call_control_id"],
        api_key=os.getenv("TELNYX_API_KEY"),
    )

    transport = FastAPIWebsocketTransport(
        websocket=runner_args.websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            vad_analyzer=SileroVADAnalyzer(),
            serializer=serializer,
        ),
    )

    

    handle_sigint = runner_args.handle_sigint

    await run_bot(transport, handle_sigint)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()