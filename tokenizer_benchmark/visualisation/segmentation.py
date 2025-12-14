from IPython.display import HTML, display

def visualize_segmentation(word, model_a, model_b):
    def render(tokens, color):
        return " ".join(
            f"<span style='padding:6px 10px; margin:4px; "
            f"background:{color}; border-radius:6px; font-weight:600;'>"
            f"{t}</span>"
            for t in tokens
        )

    html = f"""
    <h3>Word: {word}</h3>
    <p><strong>{model_a.model_name}</strong><br>
    {render(model_a.tokenize(word), "#cce5ff")}</p>
    <p><strong>{model_b.model_name}</strong><br>
    {render(model_b.tokenize(word), "#e2d9f3")}</p>
    <hr>
    """

    display(HTML(html))
