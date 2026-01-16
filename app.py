import gradio as gr
from dotenv import load_dotenv

from graph import run_super_step

load_dotenv()


async def setup():

    return


async def reset():
    # new_sidekick = Sidekick()
    # await new_sidekick.setup()
    # return "", "", None, new_sidekick
    pass


def free_resources(sidekick):
    pass


with gr.Blocks(
    title="Job Hunter", theme=gr.themes.Default(primary_hue="emerald")
) as ui:
    gr.Markdown("## Job Hunter | watch while i do the the bitter work for you")
    # sidekick = gr.State(delete_callback=free_resources)

    with gr.Row():
        chatbot = gr.Chatbot(label="Job Hunter", height=300)

    with gr.Row():
        message = gr.Textbox(
            show_label=False,
            placeholder="The job title and industry you are looking for",
        )

    with gr.Row():
        go_button = gr.Button("Search!", variant="primary")

    # ui.load(setup, [], [sidekick])
    message.submit(
        run_super_step,
        [message, chatbot],
        [chatbot],
    )

    go_button.click(
        run_super_step,
        [message, chatbot],
        [chatbot],
    )
    # reset_button.click(reset, [], [message, success_criteria, chatbot, sidekick])


ui.launch(inbrowser=True)
