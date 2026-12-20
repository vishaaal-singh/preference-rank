"""Gradio interface; model inference and research data come only from the loopback API."""
import argparse
import base64
from pathlib import Path
import html
import json
import os

os.environ["GRADIO_ANALYTICS_ENABLED"]="False"
import gradio as gr
import httpx

DEFAULT_API="http://127.0.0.1:8000"
CLASSES=("A wins","B wins","Tie")
COLORS=("#247f8c","#ba7547","#77839c")
CSS="""
.gradio-container{max-width:1180px!important;margin:auto!important}
#hero{padding:24px 30px;background:#163b4b;color:#fff;border-radius:14px;margin-bottom:14px}
#hero h1{font-size:2.1rem;margin:0 0 6px;color:white}
#hero p{color:#d9e8ec;font-size:1rem}
.panel{border:1px solid #d8e3e7;border-radius:12px;padding:18px;background:#fff}
.metric-row{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}
.metric{background:#f0f6f7;border-radius:8px;padding:12px;flex:1;min-width:120px;color:#163b4b}
.metric strong{display:block;font-size:1.16rem}
.bar-row{display:grid;grid-template-columns:80px 1fr 65px;align-items:center;gap:8px;margin:9px 0}
.bar-track{background:#e9eef0;height:14px;border-radius:7px;overflow:hidden}
.bar-fill{height:100%;border-radius:7px}
.note{color:#566775;font-size:.9rem;line-height:1.5}
.warning{background:#fff4de;color:#664409;padding:10px;border-radius:8px}
"""


def api_call(path,payload=None,base=DEFAULT_API):
    try:
        with httpx.Client(base_url=base,timeout=120,trust_env=False) as client:
            response=client.get(path) if payload is None else client.post(path,json=payload)
        if response.is_error:
            detail=response.json().get("detail","Request failed")
            if isinstance(detail,list):
                detail="; ".join(item.get("message","Invalid input") for item in detail)
            raise ValueError(str(detail))
        return response.json()
    except (httpx.RequestError,httpx.TimeoutException):
        raise ValueError("Backend unreachable or timed out. Check the local server and try again.") from None
    except json.JSONDecodeError:
        raise ValueError("Backend returned an invalid response.") from None


def payload(prompt,a,b,multiturn,calibrated=True):
    values=[prompt,a,b]
    if multiturn:
        try:
            values=[json.loads(x) for x in values]
        except (ValueError,TypeError):
            raise ValueError("Multi-turn mode requires three aligned JSON arrays.") from None
    return dict(zip(("prompt","response_a","response_b"),values),calibrated=calibrated,include_pair=True)


def bar(values):
    return "".join(f'<div class="bar-row"><b>{label}</b><div class="bar-track"><div class="bar-fill" style="width:{100*float(p):.3f}%;background:{color}"></div></div><span>{float(p):.2%}</span></div>'
                   for label,p,color in zip(CLASSES,values,COLORS))


def result_card(result):
    def metric(label,value):
        return f'<div class="metric">{html.escape(label)}<strong>{html.escape(str(value))}</strong></div>'
    c=result["truncation"]
    if c:
        trunc=f'Encoded {c["encoded_tokens"]}/{c["max_tokens"]} tokens; original content {c["original_content_tokens"]}; retained P/A/B {c["retained_content_tokens"]}; dropped turns {c["dropped_turns"]}.'
        status=f'<p class="{"warning" if c["truncated"] else "note"}">{html.escape(trunc)}</p>'
    else:
        status='<p class="note">Full text used by classical inference.</p>'
    temperature=f'T={result["temperature"]:.4f}' if result["calibrated"] else "Uncalibrated"
    cards="".join([metric("Preference",result["predicted_preference"]),metric("Confidence",f'{result["maximum_probability"]:.2%}'),
                  metric("Entropy",f'{result["predictive_entropy"]:.4f}'),metric("Latency",f'{result["latency_ms"]:.1f} ms')])
    return f'<div class="panel"><h3>{html.escape(result["configuration"])}</h3>{bar(result["probabilities"])}<div class="metric-row">{cards}</div><p class="note">{temperature} · {"Symmetric" if result["symmetric"] else "Ordinary"} · {html.escape(result["device"])}</p>{status}</div>'


def error_card(error):
    return f'<div class="warning" role="alert">{html.escape(str(error))}</div>'


def swap_responses(a,b):
    """Exchange only candidate text and invalidate the previous prediction."""
    return b,a,""


def evaluate(prompt,a,b,multiturn,mode,calibrated,base=DEFAULT_API):
    try:
        return result_card(api_call("/predict",dict(payload(prompt,a,b,multiturn,calibrated),mode=mode),base))
    except ValueError as exc:
        return error_card(exc)


def bias(prompt,a,b,multiturn,mode,calibrated,base=DEFAULT_API):
    try:
        result=api_call("/predict",dict(payload(prompt,a,b,multiturn,calibrated),mode=mode),base)
        p=result["raw_original_probabilities"]; q=result["raw_remapped_swapped_probabilities"]
        swapped=[q[1],q[0],q[2]]
        title="Final calibrated symmetric probabilities" if calibrated else "Final uncalibrated symmetric probabilities"
        raw=f'<div class="panel"><h3>Original orientation · raw</h3>{bar(p)}<h3>Swapped orientation · raw</h3>{bar(swapped)}<h3>Swapped, remapped to original classes · raw</h3>{bar(q)}</div>'
        final=f'<div class="panel"><h3>{title}</h3>{bar(result["probabilities"])}<p>Raw TV: {result["raw_order_discrepancy"]:.6f} · Final TV: {result["final_order_discrepancy"]:.6f}</p><p>Raw position A effect for this comparison: {p[0]-q[0]:+.6f}</p><p class="note">The orientation distributions are uncalibrated. Final probabilities average the two remapped distributions before applying the frozen temperature. Zero final TV follows from this construction; it does not establish universal fairness.</p></div>'
        return raw,final
    except ValueError as exc:
        return error_card(exc),""


def compare(prompt,a,b,multiturn,calibrated,base=DEFAULT_API,modes=None):
    try:
        response=api_call("/compare",dict(payload(prompt,a,b,multiturn,calibrated),modes=modes or ["lightweight","contextual"]),base)
        return tuple(result_card(result) for result in response["results"])
    except ValueError as exc:
        return error_card(exc),""


def research_tables(base=DEFAULT_API):
    r=api_call("/research/results",base=base)
    def metric_rows(items):
        return [[name,*[round(v[k],6) for k in ("log_loss","accuracy","macro_f1","swap_consistency","mean_tv")]]
                for name,v in items.items()]
    cal=[[n,v["temperature"],v["before"]["log_loss"],v["after"]["log_loss"],v["before"]["ece"],v["after"]["ece"]]
         for n,v in r["calibration"]["models"].items()]
    ci=[[n,v["log_loss"]["difference"],*v["log_loss"]["ci95"]] for n,v in r["held_out"]["bootstrap"].items()]
    verb=[[n,v["human_longer_win_rate"],v["model_longer_win_same_subset"],v["mean_longer_probability_unequal"]]
          for n,v in r["held_out"]["verbosity"].items()]
    bench=[[n,label,v["median_ms"],v["p95_ms"],s["peak_rss_mib"]] for n,s in r["local_cpu"].items() for label,v in s["cases"].items()]
    return metric_rows(r["held_out"]["leaderboard"]),metric_rows(r["development"]["ablation"]),cal,ci,verb,bench,"\n".join("- "+x for x in r["limitations"])


EXAMPLES=[["Explain gravity in one sentence.","Gravity attracts objects with mass.","Gravity is a type of light."],
          ["Write Python code that adds two numbers.","def add(a, b):\n    return a + b","def add(a, b):\n    return a - b"],
          ["Summarize why sleep matters.","Sleep supports memory, recovery and attention.","Sleep helps us feel rested."]]


def research_figures():
    root=Path(__file__).resolve().parents[2]/"reports/figures"
    figures=(("Held-out log loss","final_evaluation/log_loss.png"),("Development response-order discrepancy","bias_evaluation/tv_discrepancy.png"),("Calibration reliability","calibration/reliability_diagrams.png"))
    cards=[]
    for label,relative in figures:
        path=root/relative
        if path.is_file():
            encoded=base64.b64encode(path.read_bytes()).decode("ascii")
            cards.append(f'<div class="panel"><h3>{label}</h3><img alt="{label}" style="display:block;max-width:100%;height:auto" src="data:image/png;base64,{encoded}"></div>')
    return "".join(cards)

def build(base=DEFAULT_API):
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="teal",neutral_hue="slate"),css=CSS,title="PreferenceRank") as demo:
        gr.HTML('<div id="hero"><h1>PreferenceRank</h1><p>Compare two language model responses with calibrated human preference probabilities and response-order analysis.</p></div>')
        gr.Markdown("Predictions estimate human preferences. They do not determine factual correctness.")
        def inputs():
            p=gr.Textbox(label="User prompt",lines=3,placeholder="What was the model asked?")
            with gr.Row():
                a=gr.Textbox(label="Response A",lines=6,placeholder="First candidate")
                b=gr.Textbox(label="Response B",lines=6,placeholder="Second candidate")
            multi=gr.Checkbox(label="Multi-turn JSON arrays",value=False)
            gr.Markdown("For aligned conversations, enter JSON arrays in all three fields. Blank and null response turns follow the frozen preprocessing policy.")
            return p,a,b,multi
        with gr.Tab("Preference evaluation"):
            p,a,b,multi=inputs()
            with gr.Row():
                mode=gr.Radio(["lightweight","contextual"],value="lightweight",label="Model")
                cal=gr.Checkbox(value=True,label="Frozen calibration")
            with gr.Row():
                submit=gr.Button("Evaluate",variant="primary")
                swap=gr.Button("Swap responses")
                clear=gr.Button("Clear")
            output=gr.HTML()
            submit.click(lambda *x:evaluate(*x,base=base),[p,a,b,multi,mode,cal],output,show_progress="full",concurrency_id="preference")
            swap.click(swap_responses,[a,b],[a,b,output],show_progress="hidden",concurrency_id="preference",trigger_mode="once")
            clear.click(lambda:("","","",False,"lightweight",True,""),None,[p,a,b,multi,mode,cal,output],show_progress="hidden",concurrency_id="preference")
            gr.Examples(EXAMPLES,[p,a,b],label="Synthetic examples")
        with gr.Tab("Bias analysis"):
            p,a,b,multi=inputs()
            mode=gr.Radio(["lightweight","contextual"],value="lightweight",label="Model")
            cal=gr.Checkbox(value=True,label="Frozen calibration")
            analyze=gr.Button("Analyze response order",variant="primary")
            with gr.Row():
                raw=gr.HTML(); final=gr.HTML()
            analyze.click(lambda *x:bias(*x,base=base),[p,a,b,multi,mode,cal],[raw,final],show_progress="full")
        with gr.Tab("Model comparison"):
            p,a,b,multi=inputs()
            cal=gr.Checkbox(value=True,label="Frozen calibration")
            with gr.Accordion("Advanced configuration choices",open=False):
                choices=["lightweight","contextual","M2","M3","M3 symmetric","E1","E2","E3","E4"]
                first=gr.Dropdown(choices,value="lightweight",label="First model")
                second=gr.Dropdown(choices,value="contextual",label="Second model")
            run=gr.Button("Compare selected models",variant="primary")
            with gr.Row():
                left=gr.HTML();right=gr.HTML()
            run.click(lambda p,a,b,m,c,x,y:compare(p,a,b,m,c,base=base,modes=[x,y]),[p,a,b,multi,cal,first,second],[left,right],show_progress="full")
        with gr.Tab("Research results"):
            gr.Markdown("**Held-out test** · 5,747 comparisons · frozen protocol")
            headers=["Configuration","Log loss","Accuracy","Macro F1","Swap consistency","Mean TV"]
            held=gr.Dataframe(headers=headers,interactive=False)
            gr.Markdown("**Development** · 4,022 comparisons · factorial ablation")
            dev=gr.Dataframe(headers=headers,interactive=False)
            gr.Markdown("**Calibration** · 1,724 reserved comparisons · in-sample diagnostics")
            cal=gr.Dataframe(headers=["Configuration","T","Loss before","Loss after","ECE before","ECE after"],interactive=False)
            gr.Markdown("**Held-out paired prompt-group bootstrap** · 2,000 replicates")
            ci=gr.Dataframe(headers=["Comparison","Loss difference","95% lower","95% upper"],interactive=False)
            gr.Markdown("**Held-out verbosity** · decisive unequal-length subset")
            verb=gr.Dataframe(headers=["Configuration","Human longer win rate","Model longer win rate","Mean longer probability"],interactive=False)
            gr.Markdown("**Local CPU benchmark** · synthetic inputs")
            bench=gr.Dataframe(headers=["Mode","Input size","Median ms","P95 ms","Peak RSS MiB"],interactive=False)
            with gr.Accordion("Frozen aggregate figures",open=False):
                gr.HTML(research_figures())
            limits=gr.Markdown()
            status=gr.Markdown()
            def load():
                try: return (*research_tables(base),"")
                except ValueError as exc: return ([],[],[],[],[],[],"",str(exc))
            refresh=gr.Button("Refresh frozen results")
            refresh.click(load,None,[held,dev,cal,ci,verb,bench,limits,status])
            demo.load(load,None,[held,dev,cal,ci,verb,bench,limits,status])
    return demo


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=7860)
    parser.add_argument("--api-port",type=int,default=8000)
    args=parser.parse_args()
    build(f"http://127.0.0.1:{args.api_port}").queue(default_concurrency_limit=1,max_size=16).launch(server_name="127.0.0.1",server_port=args.port,share=False,show_error=False)


if __name__=="__main__":
    main()

