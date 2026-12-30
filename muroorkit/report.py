"""HTML report generator + sensitivity charts (matplotlib optional)."""
import html, json
def html_report(title, sections):
    """sections: list of (heading, dict). Returns standalone HTML string."""
    body=[f"<h1>{html.escape(title)}</h1>",
          "<p><i>MuroorKit preliminary estimate — assumptions in module docs.</i></p>"]
    for heading,data in sections:
        body.append(f"<h2>{html.escape(heading)}</h2><table>")
        for k,v in data.items():
            body.append(f"<tr><td>{html.escape(str(k))}</td>"
                        f"<td>{html.escape(json.dumps(v) if not isinstance(v,(int,float,str)) else str(v))}</td></tr>")
        body.append("</table>")
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title>"
            "<style>body{font-family:sans-serif;max-width:800px;margin:2em auto}"
            "table{border-collapse:collapse}td{border:1px solid #ccc;padding:4px 10px}</style>"
            "</head><body>"+"".join(body)+"</body></html>")
def write_report(path,title,sections):
    with open(path,"w",encoding="utf-8") as f: f.write(html_report(title,sections))
    return path
def sensitivity_chart(path, main_flows, left_flow):
    """U-turn sensitivity chart PNG; requires matplotlib extra."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .uturn import sensitivity_table
    rows=sensitivity_table(main_flows,left_flow)
    x=[r["main_flow"] for r in rows]
    for key,label in [("signal_delay","Signal"),("roundabout_delay","Roundabout"),
                      ("uturn_delay","Median U-turn")]:
        plt.plot(x,[r[key] for r in rows],marker="o",label=label)
    plt.xlabel("Main flow (veh/h)"); plt.ylabel("Delay (s/veh)")
    plt.title(f"Intersection delay vs main flow (left={left_flow} veh/h)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(path,dpi=120); plt.close()
    return path
