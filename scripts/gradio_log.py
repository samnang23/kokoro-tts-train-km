import gradio as gr
import re
import os

LOG_FILE = "/teamspace/studios/this_studio/.gemini/antigravity-ide/brain/5e84da1e-7459-4404-bb68-fcf60f2752be/.system_generated/tasks/task-378.log"

def parse_progress():
    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
            
        recent_log = "".join(lines[-15:])
        
        # Search backwards for the last Epoch line
        for line in reversed(lines):
            match = re.search(r'Epoch \[(\d+)/(\d+)\], Step \[(\d+)/(\d+)\]', line)
            if match:
                epoch = int(match.group(1))
                total_epochs = int(match.group(2))
                step = int(match.group(3))
                total_steps = int(match.group(4))
                
                total_progress = ((epoch - 1) * total_steps + step) / (total_epochs * total_steps)
                percent = total_progress * 100
                
                progress_html = f"""
                <div style="width: 100%; background-color: #30363d; border-radius: 8px; overflow: hidden; margin-top: 10px; margin-bottom: 20px;">
                    <div style="width: {percent:.2f}%; background-color: #3fb950; height: 28px; text-align: center; color: white; font-weight: bold; line-height: 28px; font-size: 16px;">
                        {percent:.2f}%
                    </div>
                </div>
                <h3 style="text-align: center; color: #c9d1d9;">Epoch {epoch} of {total_epochs} | Step {step} of {total_steps}</h3>
                """
                return progress_html, recent_log
        
        return "<h3>Initializing Training...</h3>", recent_log
    except Exception as e:
        return f"<h3>Error: {str(e)}</h3>", "..."

with gr.Blocks() as demo:
    gr.Markdown("<h1 style='text-align: center;'>🚀 Mobile Training Monitor</h1>")
    
    with gr.Tabs():
        with gr.Tab("📊 Progress"):
            progress_html = gr.HTML(value="Loading...")
            gr.Markdown("### Recent Log Output")
            log_output = gr.Textbox(
                lines=10,
                max_lines=10,
                show_label=False,
                interactive=False
            )
            
            # Auto-refresh loop
            timer = gr.Timer(2)
            timer.tick(parse_progress, outputs=[progress_html, log_output])

        with gr.Tab("📈 TensorBoard"):
            gr.Markdown("*Note: Paste your Endpoint IP (`136.113.108.198`) into the iframe if it asks.*")
            gr.HTML('<iframe src="https://evil-readers-sin.loca.lt" width="100%" height="700px" style="border: 1px solid #30363d; border-radius: 8px;"></iframe>')

demo.launch(share=True, theme=gr.themes.Monochrome())
