#!/usr/bin/env python3
"""Analyze supplied AI ratings for the official paired Stage 4 explanations."""
from __future__ import annotations
import csv, json, math, re, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJECT = Path(__file__).resolve().parents[1]
SCORE_COLS = [
    'tính_đúng_sự_thật_1_5', 'tính_trung_thành_1_5', 'tính_liên_quan_1_5',
    'tính_nhất_quán_1_5', 'tính_đầy_đủ_1_5', 'tính_hữu_ích_1_5']
SCORE_VI = ['Đúng sự thật','Trung thành với bằng chứng','Liên quan','Nhất quán','Đầy đủ','Hữu ích']

def col_index(ref):
    letters = re.match(r'[A-Z]+', ref).group(); value = 0
    for ch in letters: value = value*26 + ord(ch)-64
    return value

def read_xlsx_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    """Read cell values from an XLSX worksheet with only Python's stdlib."""
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
        'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    with zipfile.ZipFile(path) as z:
        workbook=ET.fromstring(z.read('xl/workbook.xml'))
        relroot=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rel={r.attrib['Id']:r.attrib['Target'] for r in relroot}
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            root=ET.fromstring(z.read('xl/sharedStrings.xml'))
            strings=[''.join(t.text or '' for t in si.findall('.//m:t',ns)) for si in root.findall('m:si',ns)]
        target=None
        for sheet in workbook.findall('.//m:sheet',ns):
            if sheet.attrib['name']==sheet_name:
                target=rel[sheet.attrib['{'+ns['r']+'}id']].lstrip('/')
                target=target if target.startswith('xl/') else 'xl/'+target
                break
        if target is None: raise KeyError(f'Không thấy sheet {sheet_name!r} trong {path.name}')
        root=ET.fromstring(z.read(target)); rows=[]
        for row in root.findall('.//m:sheetData/m:row',ns):
            values={}
            for cell in row.findall('m:c',ns):
                kind=cell.attrib.get('t'); v=cell.find('m:v',ns)
                if kind=='inlineStr': value=''.join(t.text or '' for t in cell.findall('.//m:t',ns))
                elif v is None: value=''
                elif kind=='s': value=strings[int(v.text)]
                else: value=v.text
                values[col_index(cell.attrib['r'])]=value
            if values: rows.append([values.get(i,'') for i in range(1,max(values)+1)])
    return pd.DataFrame(rows[1:],columns=rows[0]).fillna('')

def holm_adjust(p_values):
    p=np.asarray(p_values,dtype=float); order=np.argsort(p); adj=np.ones(len(p)); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,min(1.0,(len(p)-rank)*p[idx])); adj[idx]=running
    return adj

def exact_wilcoxon_sign_flip(differences):
    """Exact two-sided Wilcoxon signed-rank sign enumeration, dropping zeros."""
    d=np.asarray(differences,dtype=float); d=d[d!=0]; k=len(d)
    if k==0: return 1.0,0
    ranks=rankdata(np.abs(d),method='average')
    ranks2=np.rint(ranks*2).astype(int)
    observed=abs(float(ranks[d>0].sum()-ranks[d<0].sum()))
    observed2=observed*2
    distribution=[1]
    for weight in ranks2:
        nxt=distribution+[0]*int(weight)
        for i,count in enumerate(distribution): nxt[i+int(weight)]+=count
        distribution=nxt
    total=int(ranks2.sum()); extreme=sum(count for w,count in enumerate(distribution)
        if abs(2*w-total)>=observed2-1e-9)
    return extreme/(2**k),k

def safe_sms(text):
    out=[]
    for ch in str(text):
        n=ord(ch)
        if ch=='\r': out.append('\\r')
        elif ch=='\n': out.append('\\n')
        elif 0x7f<=n<=0x9f: out.append(f'\\u{n:04x}')
        else: out.append(ch)
    return ''.join(out)

def quote_markdown(text):
    return '\n'.join('> '+line for line in str(text).splitlines())

def validate_inputs():
    p=PROJECT; stage4=p/'results/stage4'
    results=pd.read_csv(p/'Stage_4_Explanation_Results.csv',dtype=str).fillna('')
    blind=pd.read_csv(p/'Stage_4_Blind_Evaluation.csv',dtype=str).fillna('')
    key=pd.read_csv(stage4/'official_blind_key_private.csv',dtype=str).fillna('')
    log=[json.loads(s) for s in (stage4/'official_generation_log.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    decoded=read_xlsx_sheet(p/'data/Stage_4_Explanation_Decoded_Analysis.xlsx','40 mẫu đã giải mã')
    ai=read_xlsx_sheet(p/'data/Stage_4_Explanation_Comparison_AI_Scored.xlsx','Phiếu chấm mù')
    assert len(results)==len(blind)==len(key)==len(log)==len(decoded)==len(ai)==40
    assert results['sample_id'].nunique()==20 and not results.duplicated(['sample_id','phương_pháp']).any()
    assert all(sorted(x)==['Evidence-guided','LLM-only'] for x in results.groupby('sample_id')['phương_pháp'].agg(list))
    one_per_sms=results.drop_duplicates('sample_id')
    assert one_per_sms['source_record'].nunique()==20 and one_per_sms['SMS'].nunique()==20
    for _,group in results.groupby('sample_id'):
        assert group['source_record'].nunique()==group['SMS'].nunique()==group['nhãn_thực_tế'].nunique()==group['nhãn_dự_đoán'].nunique()==1
    assert blind['mã_mù'].nunique()==key['mã_mù'].nunique()==decoded['mã_mù'].nunique()==ai['mã_mù'].nunique()==40
    assert not any(any(x in c.lower() for x in ['method','phương_pháp','sample_id','nhãn_thực_tế','ground_truth']) for c in blind.columns)
    assert all(r.get('ground_truth_disclosed') is False and 'ground_truth_after_generation' in r for r in log)
    assert all(all(str(r[c]).strip() in {'1','2','3','4','5'} for c in SCORE_COLS) for _,r in ai.iterrows())
    k=key.set_index('mã_mù'); d=decoded.set_index('mã_mù'); a=ai.set_index('mã_mù'); b=blind.set_index('mã_mù')
    for bid,row in k.iterrows():
        for c in ['sample_id','source_record','phương_pháp','nhãn_thực_tế']:
            assert str(row[c])==str(d.loc[bid,c]),(bid,c)
        for c in ['nội_dung_SMS','nhãn_dự_đoán','tóm_tắt','dấu_hiệu_quan_sát','giải_thích','giới_hạn']:
            assert str(a.loc[bid,c]).replace('\r\n','\n').replace('\r','\n')==str(b.loc[bid,c]).replace('\r\n','\n').replace('\r','\n'),(bid,c)
    rp=results.set_index(['sample_id','phương_pháp'])
    for bid,row in d.iterrows():
        rr=rp.loc[(row['sample_id'],row['phương_pháp'])]
        for c in ['source_record','nhãn_thực_tế','nhãn_dự_đoán']:
            assert str(rr[c])==str(row[c]),(bid,c)
    scores=decoded.copy()
    for c in SCORE_COLS: scores[c]=pd.to_numeric(scores[c],errors='raise')
    return results,blind,key,log,scores,ai

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results,blind,key,logs,data,ai=validate_inputs()
    score_data=[]; pvals=[]; deltas={}
    for col,label in zip(SCORE_COLS,SCORE_VI):
        pair=data.pivot(index='sample_id',columns='phương_pháp',values=col)
        diff=pair['Evidence-guided']-pair['LLM-only']; p,k=exact_wilcoxon_sign_flip(diff)
        score_data.append({'tiêu_chí':label,'n':20,
            'LLM_only_mean':pair['LLM-only'].mean(),'LLM_only_sd_mẫu':pair['LLM-only'].std(ddof=1),
            'Evidence_guided_mean':pair['Evidence-guided'].mean(),'Evidence_guided_sd_mẫu':pair['Evidence-guided'].std(ddof=1),
            'chênh_lệch_tb_EG_trừ_LLM':diff.mean(),'chênh_lệch_trung_vị':diff.median(),
            'EG_cao_hơn':int((diff>0).sum()),'bằng_nhau':int((diff==0).sum()),'EG_thấp_hơn':int((diff<0).sum()),
            'số_cặp_khác_0':k,'p_Wilcoxon_exact_hai_phía':p})
        pvals.append(p); deltas[label]=diff
    adjusted=holm_adjust(pvals)
    for row,p in zip(score_data,adjusted): row['p_Holm_6_tiêu_chí']=p
    stats=pd.DataFrame(score_data)
    out=PROJECT/'results/stage4'; figs=out/'figures';figs.mkdir(parents=True,exist_ok=True)
    stats.to_csv(out/'quantitative_summary_ai_ratings.csv',index=False,encoding='utf-8-sig')

    # Figure: descriptive means ± sample SD, plus paired win/tie/loss counts.
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(16,7),gridspec_kw={'width_ratios':[1.4,1]})
    x=np.arange(len(SCORE_VI)); width=.36
    means_a=stats['LLM_only_mean'].to_numpy(); sd_a=stats['LLM_only_sd_mẫu'].to_numpy()
    means_b=stats['Evidence_guided_mean'].to_numpy(); sd_b=stats['Evidence_guided_sd_mẫu'].to_numpy()
    ax1.bar(x-width/2,means_a,width,yerr=sd_a,capsize=3,label='LLM-only',color='#4472C4')
    ax1.bar(x+width/2,means_b,width,yerr=sd_b,capsize=3,label='Evidence-guided',color='#ED7D31')
    chart_labels=['Đúng sự thật','Trung thành\nvới bằng chứng','Liên quan','Nhất quán','Đầy đủ','Hữu ích']
    ax1.set_xticks(x,chart_labels,rotation=0,ha='center',fontsize=9);ax1.set_ylim(0,5.6);ax1.set_ylabel('Điểm trung bình (1–5)')
    ax1.set_title('Điểm AI trung bình ± SD mẫu');ax1.legend(frameon=False);ax1.grid(axis='y',alpha=.2)
    win=stats['EG_cao_hơn'].to_numpy();tie=stats['bằng_nhau'].to_numpy();loss=stats['EG_thấp_hơn'].to_numpy()
    yy=np.arange(len(SCORE_VI)); ax2.barh(yy,win,label='EG cao hơn',color='#70AD47');ax2.barh(yy,tie,left=win,label='Bằng nhau',color='#A5A5A5');ax2.barh(yy,loss,left=win+tie,label='EG thấp hơn',color='#C0504D')
    ax2.set_yticks(yy,SCORE_VI,fontsize=9);ax2.invert_yaxis();ax2.set_xlim(0,20);ax2.set_xlabel('Số cặp SMS (n=20)');ax2.set_title('So sánh ghép cặp theo điểm AI');ax2.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=1);ax2.grid(axis='x',alpha=.2)
    fig.suptitle('Giai đoạn 4 — đánh giá AI, không phải chấm điểm con người',fontsize=14);fig.tight_layout(rect=[0,0.06,1,0.93])
    chart=figs/'stage4_ai_score_comparison.png';fig.savefig(chart,dpi=180,bbox_inches='tight');plt.close(fig)

    # Pair data and representative examples.
    rubric_by_id=ai.set_index('mã_mù')
    error_samples=results[results['nhãn_thực_tế']!=results['nhãn_dự_đoán']].drop_duplicates('sample_id').sort_values('sample_id')
    insight_by_id={
        'S01':'Vấn đề quan sát được: SMS là cảnh báo chống lừa đảo (ground truth hợp lệ), nhưng score vẫn dương; top contribution `https`, `information`, `sms` lớn hơn các đóng góp âm `do`, `not`, `may`. Insight: điểm tuyến tính phản ánh tổng feature, không tự hiểu lập trường cảnh báo trong ngữ cảnh.',
        'S11':'Vấn đề quan sát được: nội dung hiển thị bị lỗi mã hóa; tổng contribution 3.221 cộng intercept −0.569 cho score 2.652, top chiều dương là `https` và `com`; danh sách top chiều âm rỗng. Insight: feature URL chiếm ưu thế số học trong mẫu này, nhưng không xác minh đích trang hay ý định.',
        'S14':'Vấn đề quan sát được: ground truth phishing nhưng score −0.133 dự đoán hợp lệ; `http`, `your`, `li` đóng góp dương, còn `app`, `to get`, `at` cùng intercept kéo tổng xuống. Insight: Evidence-guided giải thích phép cộng của model nhưng không phát hiện lỗi nhãn; URL chưa được kiểm tra bên ngoài.',
        'S19':'Vấn đề quan sát được: ground truth phishing nhưng score −0.264 dự đoán hợp lệ; `password`, `not`, `phone` đóng góp hướng hợp lệ, còn `com`, `your` hướng phishing. Insight: các n-gram dịch vụ/mật khẩu quyết định tổng score tuyến tính trên mẫu này; score không xác thực nguồn tin.',
        'S20':'Vấn đề quan sát được: SMS giao hàng hợp lệ hiển thị lỗi mã hóa; score +0.234, các feature dương nổi bật gồm `https`, `hm ru`, `https hm`. LLM-only gọi URL là rút gọn dù chưa có kiểm tra redirect. Insight: evidence mô tả tín hiệu URL trong model, không chứng minh URL độc hại.',
        'S05':'Vấn đề quan sát được: đây là dương tính thật, nhưng LLM-only gán dấu hiệu cho các feature LinearSVC đã học; prompt không cung cấp model evidence và yêu cầu tránh quy nguyên nhân nội tại. Insight: lời giải thích ngôn ngữ có thể lấn sang khẳng định về cơ chế model; Evidence-guided có thể truy nguyên feature nhưng vẫn cần kiểm tra đúng sai.',
    }
    example_ids=[*error_samples['sample_id'].tolist(),'S05']
    err_md=[]
    for sid in example_ids:
        er=results[results.sample_id==sid].iloc[0]; rows=results[results.sample_id==sid].set_index('phương_pháp')
        actual,pred=er['nhãn_thực_tế'],er['nhãn_dự_đoán']
        ev=json.loads(rows.loc['Evidence-guided','model_evidence_json'])
        score=float(ev['decision_score'])
        ai_comments=[]
        for method in ['LLM-only','Evidence-guided']:
            krow=key[(key.sample_id==sid)&(key.phương_pháp==method)].iloc[0]
            airow=rubric_by_id.loc[krow['mã_mù']]
            points=[int(airow[c]) for c in SCORE_COLS]
            comment=str(airow.get('nhận_xét_chấm_AI',''))
            point_text=', '.join(f'{label} {point}/5' for label,point in zip(SCORE_VI,points))
            ai_comments.append(f"{method}: {point_text}. Nhận xét AI: {comment.strip()}")
        sms=safe_sms(rows.loc['LLM-only','SMS'])
        expl_llm=rows.loc['LLM-only','explanation_text']
        expl_eg=rows.loc['Evidence-guided','explanation_text']
        if sid=='S05': kind='Dương tính thật — ví dụ suy diễn'
        else: kind='Dương tính giả' if pred=='Lừa đảo qua SMS' else 'Âm tính giả'
        err_md.append(f"""### {sid} — {kind}\n\n- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `{sms}`\n- **Ground truth:** {actual}. **LinearSVC dự đoán:** {pred}.\n- **Decision score:** {score:.6f} (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).\n\n**LLM-only**\n\n{quote_markdown(expl_llm)}\n\n**Evidence-guided**\n\n{quote_markdown(expl_eg)}\n\n**Điểm và nhận xét từ AI rater:** {ai_comments[0]}; {ai_comments[1]}\n\n**Vấn đề quan sát được và insight:** {insight_by_id[sid]}\n""")

    score_md='\n'.join(['| Tiêu chí | LLM-only: TB ± SD | Evidence-guided: TB ± SD | Δ EG−LLM | EG cao hơn / bằng / thấp hơn | p exact | p Holm |','|---|---:|---:|---:|---:|---:|---:|']+
        [f"| {r['tiêu_chí']} | {r['LLM_only_mean']:.2f} ± {r['LLM_only_sd_mẫu']:.2f} | {r['Evidence_guided_mean']:.2f} ± {r['Evidence_guided_sd_mẫu']:.2f} | {r['chênh_lệch_tb_EG_trừ_LLM']:+.2f} | {r['EG_cao_hơn']}/{r['bằng_nhau']}/{r['EG_thấp_hơn']} | {r['p_Wilcoxon_exact_hai_phía']:.6g} | {r['p_Holm_6_tiêu_chí']:.6g} |" for r in score_data])
    n_fn=int(((results.drop_duplicates('sample_id')['nhãn_thực_tế']=='Lừa đảo qua SMS')&(results.drop_duplicates('sample_id')['nhãn_dự_đoán']=='Hợp lệ')).sum())
    n_fp=int(((results.drop_duplicates('sample_id')['nhãn_thực_tế']=='Hợp lệ')&(results.drop_duplicates('sample_id')['nhãn_dự_đoán']=='Lừa đảo qua SMS')).sum())
    report=f'''# Giai đoạn 4 — Đánh giá lời giải thích bằng LLM\n\n## 1. Mục tiêu\nSo sánh 20 lời giải thích LLM-only với 20 Evidence-guided cho cùng 20 SMS trong test set. Gemini chỉ giải thích; classifier giữ nguyên là LinearSVC của Giai đoạn 3.\n\n## 2. Câu hỏi nghiên cứu\n1. LLM có tạo explanation dễ hiểu/phù hợp cho dự đoán SMS không?\n2. Evidence có làm tăng faithfulness và usefulness?\n3. Evidence-guided có giảm suy diễn không?\n4. Explanation phản ánh thế nào các trường hợp LinearSVC sai?\n\n## 3. Thiết kế thực nghiệm\nHai điều kiện ghép cặp trên cùng SMS. Ground truth không xuất hiện trong prompt; được dùng sau generation. Log giữ prompt, SHA-256, output thô, JSON phân tích được, token usage và trạng thái schema. Không dùng 18 request pilot.\n\n## 4. Dataset và lựa chọn mẫu\nCó 20 SMS từ test set 173: tất cả 5 lỗi LinearSVC, tất cả 12 bất đồng NB/SVM, cộng mẫu đúng theo seed 42; khử trùng theo bản ghi nguồn. Mẫu gồm 15 phishing và 5 legitimate. Do lấy mẫu có chủ đích, đây không phải mẫu đại diện để ước lượng tỷ lệ lỗi toàn test/dataset. Tập này có {n_fn} false negative và {n_fp} false positive.\n\n## 5. Cấu hình LLM\n`gemini-3.8-flash`, SDK `google-genai 3.9.0`, temperature 0, seed 42, thinking LOW, tối đa 512 output token, JSON schema. Có 40/40 response hợp lệ; 29.699 input token, 7.829 output token gồm thinking theo usage metadata. Chi phí ước tính ${0.051633:.6f} theo mức tham chiếu $0,75/triệu input và $3,75/triệu output; không phải hóa đơn và billing balance không được API xác minh.\n\n## 6. Phương pháp sinh explanation\n**LLM-only** nhận SMS và nhãn dự đoán; chỉ được nêu dấu hiệu nhìn thấy và suy luận ngôn ngữ, không được khẳng định đó là feature hay nguyên nhân nội tại của LinearSVC. **Evidence-guided** nhận cùng SMS/nhãn cộng decision score, intercept, tổng contributions và tối đa ba feature theo mỗi chiều, kèm TF-IDF/contribution. Contributions là TF-IDF × hệ số tuyến tính; score dương hướng phishing, âm hướng legitimate, boundary 0, không phải xác suất.\n\n## 7. Rubric và nguồn đánh giá\nSáu tiêu chí 1–5: đúng sự thật, trung thành với bằng chứng, liên quan, nhất quán, đầy đủ và hữu ích. Điểm lấy nguyên trạng từ `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx` và bản giải mã đi kèm; đây là **AI-based evaluation do ChatGPT thực hiện**, không phải human evaluation. Workbook ghi chú AI scorer không dùng khóa mù, nhưng method có thể đoán từ nội dung (Evidence-guided nhắc score/features); mức độ làm mù vì vậy hạn chế. Điểm không được tạo/điền thêm trong phân tích này.\n\n## 8. Kết quả định lượng\nĐộ lệch chuẩn là SD mẫu (ddof=1). Chênh lệch dương nghĩa Evidence-guided cao hơn.\n\n{score_md}\n\n![So sánh điểm AI và kết quả ghép cặp](results/stage4/figures/stage4_ai_score_comparison.png)\n\nĐiểm tối thiểu quan sát được là 3/5; relevance gần trần (4,95 cho cả hai phương pháp). Evidence-guided được chấm AI cao hơn về completeness và usefulness; factual correctness có trung bình thấp hơn. Faithfulness chênh lệch trung bình chỉ +0,05 (1 cặp cao hơn, 19 bằng). Những điểm này mô tả bộ AI rating đã cung cấp, không phải đánh giá người dùng.\n\n## 9. Phân tích thống kê\nDùng Wilcoxon signed-rank hai phía cho chênh lệch ghép cặp từng tiêu chí. Bỏ cặp có chênh lệch 0; xếp hạng trị tuyệt đối với midrank cho ties; p tính bằng liệt kê chính xác mọi hoán vị dấu trên các cặp khác 0. Giả định kiểm định là phân phối chênh lệch ghép cặp xấp xỉ đối xứng dưới giả thuyết không; điểm Likert rời rạc và n=20 làm diễn giải thận trọng. Hiệu chỉnh Holm trên sáu phép kiểm định, alpha=0,05. Sau hiệu chỉnh, Completeness (p={score_data[4]['p_Holm_6_tiêu_chí']:.6g}) và Usefulness (p={score_data[5]['p_Holm_6_tiêu_chí']:.6g}) khác 0 theo kiểm định; Factual Correctness có p chưa hiệu chỉnh {score_data[0]['p_Wilcoxon_exact_hai_phía']:.6g}, nhưng p-Holm={score_data[0]['p_Holm_6_tiêu_chí']:.4f}, không dưới 0,05. Không thấy bằng chứng thống kê sau hiệu chỉnh cho Faithfulness, Relevance hoặc Consistency. Kết quả áp dụng cho điểm do một AI rater cung cấp; không chứng minh chất lượng được người dùng cảm nhận.\n\n## 10. Phân tích định tính lỗi và ví dụ\nCác trích dẫn SMS được escape CR/LF và ký tự điều khiển để Markdown an toàn; nội dung không bị sửa. Explanations được trích đúng từ CSV chính thức.\n\n{''.join(err_md)}\n### Ghi chú về overclaim\nS05 là ví dụ dương tính thật được đưa vào để minh họa câu LLM-only gán dấu hiệu cho các feature LinearSVC đã học dù prompt không có model evidence và yêu cầu tránh quy nguyên nhân nội tại. Ở S20, LLM-only gọi URL `hm.ru/SrPgEJ` là “liên kết rút gọn” khi chưa kiểm tra redirect. S11 gọi line break là “ký tự điều khiển xuống dòng không chuẩn”; đây không phải bằng chứng về nội dung SMS độc hại.\n\nĐối chiếu thủ công 20 output Evidence-guided với model evidence đã lưu: các decision score và feature được nêu khớp danh sách/contribution; trong các ví dụ lỗi, hướng score và phép cộng contribution + intercept chính xác. Việc này không xác minh ngữ nghĩa hoặc tính đúng của từng nhận xét ChatGPT scorer.\n\n## 11. Phát hiện chính\n- Q1: model tạo được JSON tiếng Việt có cấu trúc cho 40/40 lượt. Điểm AI về liên quan cao (4,95), nhưng chưa có human study nên chưa kết luận người dùng thấy dễ hiểu/hữu ích.\n- Q2: AI rating faithfulness gần như không đổi (4,00 so với 3,95); usefulness tăng trong bộ rating (4,95 so với 3,95), nhưng chỉ là AI-based.\n- Q3: Evidence-guided có điểm AI completeness cao hơn và nêu được phép tính/feature hai chiều; tuy nhiên chưa chứng minh giảm hallucination tổng thể. Output LLM-only đôi lúc vẫn đưa suy luận nội tại/URL chưa được xác minh. AI scores cho factual correctness thấp hơn ở Evidence-guided, nhưng sau Holm khác biệt không đạt 0,05.\n- Q4: Với 2 FN và 3 FP, cả hai điều kiện giải thích nhãn LinearSVC dự đoán. Evidence giúp mô tả vì sao score đi về nhãn đó; nó không sửa nhãn và không cho phép Gemini biết ground truth.\n\n## 12. Giới hạn\nMột AI rater duy nhất; không có human evaluation, inter-rater reliability hay kiểm tra mù hoàn toàn. AI rater có thể suy ra điều kiện từ score/features trong nội dung. Likert ordinal, n=20, nhiều ties/ceiling, lựa chọn mẫu thiên lệch theo lỗi/bất đồng, chỉ một dataset/test split và một model LLM. Chi phí chỉ ước tính. Đối chiếu evidence được thực hiện trong project, không phải đánh giá độc lập bên ngoài.\n\n## 13. Kết luận\nTrong bộ AI ratings hiện có, Evidence-guided được chấm cao hơn về completeness và usefulness sau điều chỉnh Holm; faithfulness gần như ngang nhau, còn factual correctness trung bình thấp hơn nhưng không đạt ý nghĩa sau hiệu chỉnh. Vì rater là AI, mức độ làm mù hạn chế và chưa có human scores, đây là kết quả thăm dò, không đủ kết luận Evidence-guided tốt hơn cho người dùng. Cần human evaluation độc lập trước kết luận cuối về usefulness/faithfulness.\n\n**Nguồn kết quả:** `Stage_4_Explanation_Results.csv`, `Stage_4_Explanation_Decoded_Analysis.xlsx`, `Stage_4_Explanation_Comparison_AI_Scored.xlsx`, `results/stage4/official_generation_log.jsonl`. Dữ liệu đầu vào được giữ nguyên.\n'''
    (PROJECT/'Stage_4_Explanation_Report.md').write_text(report,encoding='utf-8')
    # Update stage4 README, retaining operational instructions and adding analysis summary.
    readme=f'''# Giai đoạn 4 — Giải thích dự đoán bằng Gemini\n\n## Kết quả\nĐã sinh 40 explanation chính thức cho 20 SMS ghép cặp: 20 LLM-only, 20 Evidence-guided; 40/40 JSON hợp lệ. Pilot 18 request không được tính vào batch chính thức. Ground truth không có trong prompt.\n\nĐiểm chấm được lấy từ workbook AI do người dùng cung cấp, là AI-based evaluation chứ không phải human evaluation. Sau Wilcoxon signed-rank ghép cặp và hiệu chỉnh Holm cho sáu tiêu chí, điểm Evidence-guided cao hơn về Completeness và Usefulness trong bộ điểm này; chưa kết luận hiệu quả cho người dùng. Xem `Stage_4_Explanation_Report.md` và `notebooks/Stage_4_Analysis.ipynb`.\n\n## Tệp chính\n- Notebook sinh/kiểm tra output: `notebooks/Stage_4_LLM_Explanation.ipynb`.\n- Notebook phân tích điểm AI: `notebooks/Stage_4_Analysis.ipynb`.\n- Báo cáo: `Stage_4_Explanation_Report.md`.\n- Kết quả ghép cặp: `Stage_4_Explanation_Results.csv`.\n- Phiếu mù: `Stage_4_Blind_Evaluation.csv` (dùng cho đánh giá thủ công; không có điểm AI).\n- Workbook do người dùng cung cấp: `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx` và `data/Stage_4_Explanation_Decoded_Analysis.xlsx`.\n- Prompt và log: `Stage_4_Explanation_Prompts.md`, `results/stage4/official_generation_log.jsonl`.\n- Summary số liệu tái tính: `results/stage4/quantitative_summary_ai_ratings.csv`; biểu đồ `results/stage4/figures/stage4_ai_score_comparison.png`.\n- Khóa nối mã mù riêng: `results/stage4/official_blind_key_private.csv`; chỉ mở sau khi chấm mù.\n\n## Cấu hình và chi phí\nModel `gemini-3.8-flash`; temperature 0; seed 42; thinking LOW; max output 512; JSON schema. Batch ghi nhận 29.699 input tokens và 7.829 output tokens. Chi phí ước tính ${0.051633:.6f} USD theo giá tham chiếu $0,75/triệu input và $3,75/triệu output; không phải hóa đơn. Billing balance không xác minh được qua API. Không bật Auto-reload, không tự nạp thêm tiền.\n\n## Phân tích có thể tái lập\nTrong project environment, chạy `python src/analyze_stage4.py` để kiểm tra mapping/điểm, tái tính statistics và xuất báo cáo/biểu đồ/notebook. Script không gọi Gemini và không chỉnh sửa workbook nguồn. Notebook Stage 4 Analysis đọc lại CSV/XLSX và thực thi kiểm tra/thống kê từ đầu đến cuối.\n\n## Lưu ý đánh giá\nĐiểm có nguồn từ một AI rater (ChatGPT), không phải đánh giá con người; method có thể được suy đoán từ nội dung explanation dù mã mù. Tất cả điểm gốc được giữ nguyên; không có điểm nào được tạo thêm trong phân tích.\n'''
    (PROJECT/'README_Stage_4.md').write_text(readme,encoding='utf-8')

    literature=PROJECT.parent/'Literature_Survey_Smishing.md'
    final=f'''# Báo cáo tổng kết dự án SmishX\n\n## Phạm vi và nguồn\nDự án triển khai bốn giai đoạn: khảo sát tài liệu, baseline TF-IDF, thực nghiệm so sánh và mở rộng giải thích bằng Gemini. Tóm tắt Giai đoạn 1 dựa trên [Literature Survey gốc](../Literature_Survey_Smishing.md), báo cáo/notebook baseline hiện có và bài SmishX SOUPS 2025. Không sửa các số liệu gốc của Giai đoạn 1–3.\n\n## 1. Literature Survey\nBài trung tâm Wang et al. giới thiệu SmishX, một hệ thống agentic LLM gồm trích xuất SMS, thu thập ngữ cảnh bên ngoài (URL redirects, lịch sử domain, HTML/screenshot và thông tin thương hiệu), phát hiện và tạo explanation ngắn. Tác giả báo cáo accuracy tổng thể 98,8% trên bộ SMS 1.200 mẫu và nghiên cứu người dùng N=175; độ chính xác phân loại người tham gia tăng từ 0,712 lên 0,928 sau khi xem explanation, SUS trung bình 82,6. Đây là kết quả của paper trên dữ liệu/thiết kế riêng, không dùng làm baseline trực tiếp cho project này. Survey cũng phân biệt phishing, spam và legitimate, nhấn mạnh giới hạn về adversarial testing, generalization và khả năng người dùng tin nhầm AI. [Bài báo SOUPS 2025](https://www.usenix.org/system/files/soups2025-wang.pdf).\n\n## 2. Baseline Implementation\nDataset có 1.200 dòng cấu trúc hợp lệ; 25 dòng trùng cùng nhãn bị gộp, không có dòng lỗi cấu trúc hoặc xung đột nhãn. Sau loại 312 spam, tập nhị phân có 863 SMS: 610 legitimate và 253 phishing. Split phân tầng 80/20, seed 42: 690 train, 173 test. Cả hai baseline dùng word TF-IDF unigram/bigram, `sublinear_tf=True`; NB là MultinomialNB(alpha=1.0), SVM là LinearSVC(C=1.0).\n\n| Mô hình | Accuracy | Precision phishing | Recall phishing | F1 phishing | FN |\n|---|---:|---:|---:|---:|---:|\n| TF-IDF + MultinomialNB | 0.9133 | 0.9500 | 0.7451 | 0.8352 | 13 |\n| TF-IDF + LinearSVC | 0.9711 | 0.9423 | 0.9608 | 0.9515 | 2 |\n\nTrên split này, SVM phát hiện thêm phishing và có ít FN hơn; NB có precision cao hơn một chút. Đây là so sánh một test split. Chi tiết: `REPORT_NB.md`, `REPORT_SVM.md` và notebook baseline trong `notebooks/`.\n\n## 3. Experimentation & Analysis\nGiai đoạn 3 giữ nguyên test split, so sánh word unigram, word unigram/bigram, char/char_wb n-grams cho cả hai classifier và thực hiện 5-fold CV chỉ trên train để chọn cấu hình. `char_wb_3_5 + LinearSVC` được chọn theo CV F1 phishing (0.9521); trên test đạt accuracy 0.9711, precision 0.9423, recall 0.9608, F1 0.9515 và 2 FN, bằng baseline LinearSVC ở các metrics tổng hợp. 12 bất đồng NB/SVM được phân tích. Kết quả không chứng minh cấu hình tốt nhất ngoài split hiện tại. Xem `Stage_3_Experimental_Report.md` và notebook Stage 3.\n\n## 4. LLM-based Explanation Extension\nDùng Gemini `gemini-3.8-flash`, temperature 0, seed 42, thinking LOW, max 512 tokens, JSON schema. Trên 20 SMS chọn có chủ đích (mọi 5 lỗi LinearSVC, 12 bất đồng NB/SVM và mẫu bổ sung), tạo 20 LLM-only và 20 Evidence-guided. Ground truth không nằm trong prompt. 40/40 JSON hợp lệ; usage 29.699 input và 7.829 output token. Chi phí ước tính $0.051633 theo mức giá tham chiếu, không phải hóa đơn.\n\nĐiểm lấy từ workbook do người dùng cung cấp được ghi nhận là **AI-based evaluation (ChatGPT), không phải human evaluation**. Theo điểm AI, Evidence-guided cao hơn về completeness (4.90±0.31 so với 3.95±0.22; 19 cặp cao hơn, 1 bằng) và usefulness (4.95±0.22 so với 3.95±0.22; cả 20 cặp cao hơn). Sau Wilcoxon ghép cặp hai phía và Holm trên sáu tiêu chí, lần lượt p=1.91×10⁻⁵ và 1.14×10⁻⁵. Faithfulness gần bằng (4.00±0.00 so với 3.95±0.22; 19 cặp hòa); factual correctness thấp hơn ở Evidence-guided (3.95±0.22 so với 4.30±0.57; p-Holm=0.0625, không đạt 0.05). Không kết luận phương pháp tốt hơn cho người dùng vì chỉ có AI rater và việc làm mù có thể bị suy đoán qua nội dung.\n\nError analysis gồm 2 FN và 3 FP trong mẫu. Evidence-guided giải thích chiều decision score/contributions nhưng không đổi nhãn. LLM-only đôi lúc đưa ra suy luận nội tại không được chứng minh hoặc gọi URL là rút gọn khi chưa kiểm tra redirect. Các ví dụ đầy đủ và giới hạn nằm trong `Stage_4_Explanation_Report.md`.\n\n## 5. Overall Findings\n- Baseline SVM giảm FN đáng kể so với NB trên cùng split; NB giữ precision nhỉnh hơn.\n- Giai đoạn 3 cho thấy char-level/tuning chưa cải thiện metrics test so với word LinearSVC trong dữ liệu này.\n- Evidence-guided có điểm AI cao hơn về đầy đủ/hữu ích, còn faithfulness gần như ngang; factual correctness không cho thấy lợi thế sau hiệu chỉnh.\n- Các điểm ở Giai đoạn 4 không thay thế đánh giá con người và không xác nhận ích lợi thực tế cho người nhận SMS.\n\n## 6. Limitations\nMột dataset và split test duy nhất; dữ liệu mất cân bằng, có một số nội dung bị lỗi mã hóa. Mẫu Giai đoạn 4 gồm 20 SMS chọn có chủ đích, không đại diện test. Chỉ một AI rater, method có khả năng bị đoán từ nội dung; thang Likert 1–5 có ceiling effect/ties. Gemini chỉ nhận SMS và model evidence, không xác minh redirect/website/brand; explanations không phải bằng chứng ground truth. Chi phí là ước tính theo giá tham chiếu. Kết quả của SmishX paper không thể so sánh trực tiếp với các baseline trong project.\n\n## 7. Future Work\n1. Thu thập đánh giá độc lập của người chấm chính và người chấm thứ hai; giữ blind protocol và báo inter-rater agreement.\n2. Kiểm định độ trung thành tự động bằng cách đối chiếu feature contributions/decision score với model artifact, song song với rubric người.\n3. Mở rộng test theo thời gian, ngôn ngữ và nguồn dữ liệu; audit lỗi mã hóa, deduplicate trước split, giữ tách spam/phishing/legitimate nếu nhãn hỗ trợ.\n4. Đánh giá calibration, chi phí FP/FN, subgroup URL/no-URL và robustness trước URL obfuscation/adversarial prompts.\n5. Nếu nghiên cứu usefulness, làm user study với người dùng thật; không suy luận khả năng phát hiện của người từ điểm AI.\n\n## Tệp kết quả chính\n- Literature Survey: [Literature_Survey_Smishing.md](../Literature_Survey_Smishing.md)\n- Baseline: `REPORT_NB.md`, `REPORT_SVM.md`, `notebooks/tfidf_naive_bayes.ipynb`, `notebooks/tfidf_svm.ipynb`\n- Giai đoạn 3: `Stage_3_Experimental_Report.md`, `notebooks/Stage_3_Experimentation_Analysis.ipynb`\n- Giai đoạn 4: `Stage_4_Explanation_Report.md`, `notebooks/Stage_4_LLM_Explanation.ipynb`, `notebooks/Stage_4_Analysis.ipynb`\n'''
    (PROJECT/'FINAL_PROJECT_REPORT.md').write_text(final,encoding='utf-8')
    # Append a pointer to the existing README without replacing earlier baseline documentation.
    readme_path=PROJECT/'README.md'; old=readme_path.read_text(encoding='utf-8')
    block='\n\n## Giai đoạn 4 và báo cáo tổng kết\n\n- Đánh giá Gemini: `Stage_4_Explanation_Report.md` và `notebooks/Stage_4_Analysis.ipynb`.\n- 40 explanation chính thức: `Stage_4_Explanation_Results.csv`; phiếu AI chấm và bản đã giải mã nguồn ở `data/`.\n- Tóm lược toàn bộ project: `FINAL_PROJECT_REPORT.md`.\n'
    if '## Giai đoạn 4 và báo cáo tổng kết' not in old: readme_path.write_text(old.rstrip()+block,encoding='utf-8')

    # Build an executable analysis notebook, free of API keys and generation calls.
    import nbformat as nbf
    nb=nbf.v4.new_notebook(); cells=[]
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md('''# Phân tích Giai đoạn 4 — Gemini explanation\n\nNotebook này phân tích các điểm **AI-based** đã được cung cấp trong workbook. Không gọi Gemini, không thay đổi file nguồn và không tự chấm lại. Kết quả không phải human evaluation.''')
    md('## 1. Mục tiêu và Research Questions\nSo sánh LLM-only với Evidence-guided theo sáu tiêu chí, trên 20 SMS ghép cặp. Đánh giá gồm trung bình/SD, chênh lệch ghép cặp, kiểm định Wilcoxon và error analysis. RQ về usefulness cho người chỉ có thể trả lời tạm thời từ AI rater.')
    md('## 2. Nguồn dữ liệu và kiểm tra integrity\nNguồn điểm là `data/Stage_4_Explanation_Decoded_Analysis.xlsx`; bản chấm gốc là `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx`. Script đọc XLSX bằng thư viện chuẩn, đối chiếu mã mù với private key/CSV/log, kiểm tra điểm 1–5, prompt không chứa ground truth, và đủ một dòng cho mỗi phương pháp/SMS.')
    code('''from pathlib import Path
import json, re, zipfile, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from scipy.stats import rankdata
import matplotlib.pyplot as plt
PROJECT=Path.cwd()
if not (PROJECT/'Stage_4_Explanation_Results.csv').exists():
    PROJECT=Path('/Users/johnnytran/Projects/NLP_SmishX/smishing-baseline')
SCORES=['tính_đúng_sự_thật_1_5','tính_trung_thành_1_5','tính_liên_quan_1_5','tính_nhất_quán_1_5','tính_đầy_đủ_1_5','tính_hữu_ích_1_5']
def read_sheet(path, sheet_name):
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    def colnum(ref):
        n=0
        for ch in re.match(r'[A-Z]+',ref).group(): n=n*26+ord(ch)-64
        return n
    with zipfile.ZipFile(path) as z:
        wb=ET.fromstring(z.read('xl/workbook.xml')); rr=ET.fromstring(z.read('xl/_rels/workbook.xml.rels')); rel={x.attrib['Id']:x.attrib['Target'] for x in rr}
        ss=[]
        if 'xl/sharedStrings.xml' in z.namelist(): ss=[''.join(t.text or '' for t in x.findall('.//m:t',ns)) for x in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)]
        sh=next(x for x in wb.findall('.//m:sheet',ns) if x.attrib['name']==sheet_name); target=rel[sh.attrib['{'+ns['r']+'}id']].lstrip('/'); target=target if target.startswith('xl/') else 'xl/'+target
        rows=[]
        for row in ET.fromstring(z.read(target)).findall('.//m:sheetData/m:row',ns):
            vals={}
            for c in row.findall('m:c',ns):
                typ=c.attrib.get('t'); v=c.find('m:v',ns)
                val=''.join(t.text or '' for t in c.findall('.//m:t',ns)) if typ=='inlineStr' else (ss[int(v.text)] if typ=='s' else v.text if v is not None else '')
                vals[colnum(c.attrib['r'])]=val
            if vals: rows.append([vals.get(i,'') for i in range(1,max(vals)+1)])
    return pd.DataFrame(rows[1:],columns=rows[0]).fillna('')
ratings=read_sheet(PROJECT/'data/Stage_4_Explanation_Decoded_Analysis.xlsx','40 mẫu đã giải mã')
ratings[SCORES]=ratings[SCORES].apply(pd.to_numeric)
ratings.shape, ratings['sample_id'].nunique(), ratings['phương_pháp'].value_counts().to_dict()''')
    md('## 3. Rubric và nguồn điểm\nRubric dùng thang 1–5 cho factual correctness, faithfulness, relevance, consistency, completeness, usefulness. Điểm trong file được ChatGPT tạo; không phải điểm con người. Method labels được giải mã sau đó, nhưng dấu hiệu trong văn bản có thể làm lộ điều kiện cho người chấm AI.')
    code('''results=pd.read_csv(PROJECT/'Stage_4_Explanation_Results.csv',dtype=str).fillna('')
blind=pd.read_csv(PROJECT/'Stage_4_Blind_Evaluation.csv',dtype=str).fillna('')
key=pd.read_csv(PROJECT/'results/stage4/official_blind_key_private.csv',dtype=str).fillna('')
logs=[json.loads(x) for x in (PROJECT/'results/stage4/official_generation_log.jsonl').read_text().splitlines() if x.strip()]
assert len(results)==len(blind)==len(key)==len(logs)==40
assert results.groupby('sample_id')['phương_pháp'].nunique().eq(2).all()
assert not results.duplicated(['sample_id','phương_pháp']).any()
one_per_sms=results.drop_duplicates('sample_id')
assert one_per_sms['source_record'].nunique()==one_per_sms['SMS'].nunique()==20
assert results.groupby('sample_id')[['source_record','SMS','nhãn_thực_tế','nhãn_dự_đoán']].nunique().eq(1).all().all()
assert all(r['ground_truth_disclosed'] is False for r in logs)
assert all(r['schema_valid'] for r in logs)
assert ratings[SCORES].apply(lambda c:c.between(1,5).all()).all()
print('Đạt: 20 SMS, 40 cặp/phản hồi; sáu điểm đều 1–5; ground truth không vào prompt.')''')
    md('## 4. Điểm trung bình và độ lệch chuẩn\nSD được tính theo mẫu (n−1). Điểm cao hơn biểu thị đánh giá AI cao hơn; không suy rộng sang cảm nhận con người.')
    code('''labels=['Đúng sự thật','Trung thành với bằng chứng','Liên quan','Nhất quán','Đầy đủ','Hữu ích']
summary_rows=[]; deltas={}; raw_p=[]; n_nonzero=[]
for c,label in zip(SCORES,labels):
    pair=ratings.pivot(index='sample_id',columns='phương_pháp',values=c)
    d=pair['Evidence-guided']-pair['LLM-only']; deltas[label]=d
    summary_rows.append({'Tiêu chí':label,'LLM-only TB':pair['LLM-only'].mean(),'LLM-only SD':pair['LLM-only'].std(ddof=1),'Evidence-guided TB':pair['Evidence-guided'].mean(),'Evidence-guided SD':pair['Evidence-guided'].std(ddof=1),'Delta TB':d.mean(),'EG cao hơn':(d>0).sum(),'Bằng':(d==0).sum(),'EG thấp hơn':(d<0).sum()})
pd.DataFrame(summary_rows).round(4)''')
    md('## 5. So sánh ghép cặp và kiểm định\nWilcoxon signed-rank hai phía. Cặp chênh lệch 0 bị loại; ties dùng midrank. p-value được tính bằng liệt kê chính xác mọi hoán vị dấu của chênh lệch khác 0. Giả định: chênh lệch ghép cặp đối xứng dưới H₀. Hiệu chỉnh Holm trên sáu tiêu chí; alpha=0,05. Thang Likert rời rạc, nhiều ties và n=20 khiến đây là phân tích thăm dò.')
    code('''def exact_wilcoxon(d):
    d=np.asarray(d,dtype=float); d=d[d!=0]; k=len(d)
    if k==0:return 1.0,0
    ranks=rankdata(np.abs(d),method='average'); weights=np.rint(ranks*2).astype(int)
    obs=abs(float(ranks[d>0].sum()-ranks[d<0].sum()))*2
    dist=[1]
    for w in weights:
        nxt=dist+[0]*int(w)
        for i,v in enumerate(dist):nxt[i+int(w)]+=v
        dist=nxt
    total=int(weights.sum()); extreme=sum(v for s,v in enumerate(dist) if abs(2*s-total)>=obs-1e-9)
    return extreme/(2**k),k
def holm(ps):
    ps=np.asarray(ps); order=np.argsort(ps); out=np.ones(len(ps)); cur=0
    for i,j in enumerate(order):cur=max(cur,min(1,(len(ps)-i)*ps[j]));out[j]=cur
    return out
tests=[]
for label,d in deltas.items():
    p,n=exact_wilcoxon(d);tests.append({'Tiêu chí':label,'cặp khác 0':n,'p hai phía':p})
for row,p in zip(tests,holm([x['p hai phía'] for x in tests])):row['p Holm (6)']=p
pd.DataFrame(tests)''')
    md('## 6. Biểu đồ\nBiểu đồ hiển thị trung bình ± SD mẫu và số cặp mà Evidence-guided cao hơn, bằng hoặc thấp hơn. Các điểm đã được ghép theo `sample_id`.')
    code('''stats=pd.DataFrame(summary_rows); fig,(ax1,ax2)=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1.4,1]})
x=np.arange(len(labels));w=.36
ax1.bar(x-w/2,stats['LLM-only TB'],w,yerr=stats['LLM-only SD'],capsize=3,label='LLM-only')
ax1.bar(x+w/2,stats['Evidence-guided TB'],w,yerr=stats['Evidence-guided SD'],capsize=3,label='Evidence-guided')
ax1.set_xticks(x,labels,rotation=25,ha='right');ax1.set_ylim(0,5.5);ax1.set_ylabel('Điểm AI (1–5)');ax1.set_title('Trung bình ± SD mẫu');ax1.legend();ax1.grid(axis='y',alpha=.2)
win=[int((d>0).sum()) for d in deltas.values()];tie=[int((d==0).sum()) for d in deltas.values()];loss=[int((d<0).sum()) for d in deltas.values()];y=np.arange(6)
ax2.barh(y,win,label='EG cao hơn');ax2.barh(y,tie,left=win,label='Bằng');ax2.barh(y,loss,left=np.array(win)+np.array(tie),label='EG thấp hơn')
ax2.set_yticks(y,labels);ax2.invert_yaxis();ax2.set_xlim(0,20);ax2.set_xlabel('Số cặp');ax2.set_title('Kết quả ghép cặp');ax2.legend();ax2.grid(axis='x',alpha=.2)
fig.suptitle('Điểm của AI rater — không phải đánh giá người dùng');fig.tight_layout();plt.show()''')
    md('## 7. Error Analysis: lỗi classifier\nMẫu lỗi gồm 2 FN và 3 FP. Ground truth được dùng ở giai đoạn phân tích sau khi explanation đã được sinh; không được gửi trong prompt. Hai FN S14/S19 có decision score âm và được cả hai điều kiện giải thích theo dự đoán hợp lệ. Ba FP S01/S11/S20 được cả hai giải thích theo nhãn phishing, dù ground truth hợp lệ.')
    code('''errors=results[results['nhãn_thực_tế']!=results['nhãn_dự_đoán']].drop_duplicates('sample_id').sort_values('sample_id')
for _,err in errors.iterrows():
    pair=results[results['sample_id']==err['sample_id']].set_index('phương_pháp')
    print()
    print(f"{err['sample_id']} — thực tế: {err['nhãn_thực_tế']}; dự đoán: {err['nhãn_dự_đoán']}; score: {err['decision_score']}")
    print('SMS:',err['SMS'])
    print('LLM-only:',pair.loc['LLM-only','explanation_text'])
    print('Evidence-guided:',pair.loc['Evidence-guided','explanation_text'])''')
    md('## 8. Ví dụ suy diễn và giới hạn evidence\nS01/S05 LLM-only đôi lúc suy đoán về feature nội tại dù prompt cấm khẳng định nguyên nhân. S20 gọi URL là “rút gọn” nhưng không có redirect check; S11 xem line break như dấu hiệu không chuẩn. Evidence-guided được rà soát với evidence lưu: score/contribution nêu trong các output khớp; việc score hướng lớp nào không chứng minh nội dung nhãn thật.')
    md('## 9. Trả lời Research Questions\n**RQ1:** sinh được output có cấu trúc; điểm relevance AI cao, nhưng chưa có người dùng đánh giá. **RQ2:** AI faithfulness gần ngang, usefulness tăng trong bộ chấm AI; không kết luận cho con người. **RQ3:** chưa đủ bằng chứng rằng Evidence-guided giảm hallucination; vẫn có overclaim ở LLM-only và AI factual score thấp hơn cho Evidence-guided. **RQ4:** explanation phản ánh decision score khi classifier sai nhưng không sửa được lỗi; không biết ground truth khi sinh.')
    md('## 10. Limitations và kết luận\nChỉ một AI rater, đánh giá có thể đoán điều kiện từ nội dung, 20 SMS chọn có chủ đích, 1 test split, điểm Likert có ceiling/ties. Wilcoxon yêu cầu đối xứng và kết quả thăm dò. Kết luận phù hợp hiện tại: điểm AI cao hơn cho completeness/usefulness ở Evidence-guided sau Holm; chưa có bằng chứng về lợi ích cho người dùng, và không có đánh giá human.')
    nb['cells']=cells; nb['metadata']={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}}
    nbf.write(nb,PROJECT/'notebooks/Stage_4_Analysis.ipynb')
    print(json.dumps({'validations':'passed','score_rows':len(data),'error_rows':len(error_samples),'report':str(PROJECT/'Stage_4_Explanation_Report.md'),'final_report':str(PROJECT/'FINAL_PROJECT_REPORT.md'),'chart':str(chart)},ensure_ascii=False))

if __name__=='__main__': main()
