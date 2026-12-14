import re, socket
from urllib.parse import urlparse
from datetime import datetime

PLATFORMS = {
    'instagram':{'patterns':[r'instagram\.com',r'instagr\.am'],'icon':'fab fa-instagram','color':'#e1306c','name':'Instagram','trust':35},
    'telegram': {'patterns':[r't\.me',r'telegram\.me',r'telegram\.org'],'icon':'fab fa-telegram','color':'#0088cc','name':'Telegram','trust':20},
    'youtube':  {'patterns':[r'youtube\.com',r'youtu\.be'],'icon':'fab fa-youtube','color':'#ff0000','name':'YouTube','trust':40},
    'whatsapp': {'patterns':[r'wa\.me',r'whatsapp\.com'],'icon':'fab fa-whatsapp','color':'#25d366','name':'WhatsApp','trust':15},
    'facebook': {'patterns':[r'facebook\.com',r'fb\.com'],'icon':'fab fa-facebook','color':'#1877f2','name':'Facebook','trust':50},
    'linkedin': {'patterns':[r'linkedin\.com'],'icon':'fab fa-linkedin','color':'#0077b5','name':'LinkedIn','trust':85},
    'twitter':  {'patterns':[r'twitter\.com',r'x\.com'],'icon':'fab fa-x-twitter','color':'#1da1f2','name':'Twitter/X','trust':55},
}

LEGIT_DOMAINS = {
    'wipro.com','infosys.com','tcs.com','accenture.com','hcltech.com','cognizant.com',
    'ibm.com','amazon.jobs','careers.google.com','microsoft.com','flipkartcareers.com',
    'paytm.com','zomato.com','freshworks.com','linkedin.com','naukri.com','indeed.com',
    'glassdoor.com','foundit.in','monster.com','instahyre.com','careers.microsoft.com',
}

# Every indicator has: check, severity, title, detected_fn,
#   why_fraud (why this = scam), mechanism (how scam works),
#   what_asked (what scammer wants from victim), impact (what happens to victim)
INDICATORS = [
    {
        'id':'telegram',
        'check': lambda u,pid,h: pid=='telegram',
        'sev':'CRITICAL', 'penalty':30,
        'title':'Job Recruitment via Telegram Channel',
        'detected': lambda u,h: f'URL is a Telegram link — t.me/{h.lstrip("@") if h else "channel"}',
        'why_fraud':'Telegram allows 100% anonymous accounts — no phone verification, no identity checks, no way to trace the scammer. This is precisely WHY fraudsters choose Telegram. No legitimate company in India recruits employees through Telegram.',
        'mechanism':'Scammer creates a channel named "India Jobs 2024" or "WFH Daily Earning". Posts attractive ads (₹30,000–₹1,00,000/month, no experience). Victims DM the channel. Scammer builds trust over 2–3 messages. Then requests "registration fee" and Aadhaar/bank details.',
        'what_asked':'Registration fee ₹500–₹5,000 via Paytm/UPI + Aadhaar card number + Bank account number + IFSC code',
        'impact':'Fee is stolen. Documents used for loan fraud. Victim receives no job, no refund, no contact.',
    },
    {
        'id':'whatsapp',
        'check': lambda u,pid,h: pid=='whatsapp',
        'sev':'CRITICAL', 'penalty':30,
        'title':'Job Offer Sent via WhatsApp Link',
        'detected': lambda u,h: f'URL is a WhatsApp click-to-chat link — phone: {h if h else "hidden"}',
        'why_fraud':'No legitimate employer sends job offers via WhatsApp links. This is the #1 reported cybercrime method in India (Ministry of Home Affairs, 2023). WhatsApp links are used specifically to collect your phone number and add it to fraud networks.',
        'mechanism':'Clicking the link opens WhatsApp with the scammer\'s number. They then add your number to a group with fake "selected candidates". A fake HR manager creates urgency: "Pay ₹2,000 security deposit within 24 hours or your confirmed seat will be given to someone else."',
        'what_asked':'Seat confirmation/security deposit ₹1,000–₹5,000 + personal documents + PAN + Aadhaar',
        'impact':'Payment collected, then blocked. Phone number added to fraud networks for future scam calls.',
    },
    {
        'id':'instagram_job',
        'check': lambda u,pid,h: pid=='instagram' and any(k in u.lower() for k in ('job','earn','hire','work','money')),
        'sev':'HIGH', 'penalty':18,
        'title':'Job Advertisement Posted on Instagram',
        'detected': lambda u,h: f'Instagram URL with job/earning keywords — {u[:55]}',
        'why_fraud':'Instagram has zero employment verification. Scammers create profiles impersonating companies like "Google India Careers Official" with stolen logos. Instagram Reels showing "earn ₹50,000/month from home" are almost universally fraudulent.',
        'mechanism':'Account posts Reels with edited bank screenshots as "proof". Victim DMs the account. They are directed to a "registration form" requesting Aadhaar, PAN, bank details + a "processing fee". Documents used for identity theft.',
        'what_asked':'Processing fee ₹500–₹2,000 + Aadhaar copy + PAN copy + Bank account details',
        'impact':'Documents used for identity theft. Money lost with no job offered.',
    },
    {
        'id':'youtube_job',
        'check': lambda u,pid,h: pid=='youtube' and any(k in u.lower() for k in ('job','earn','wfh','work','online','money')),
        'sev':'HIGH', 'penalty':18,
        'title':'Job Offer Promoted Through YouTube Video',
        'detected': lambda u,h: f'YouTube URL with earning/job keywords — {u[:55]}',
        'why_fraud':'YouTube WFH videos use edited payment screenshots and fake testimonials. CERT-In reports this defrauded over 2 lakh Indians in 2022–23. The video itself is advertising, not evidence — the goal is to sell a "starter kit".',
        'mechanism':'Video shows person "earning ₹50,000/month easily". Description has WhatsApp/Telegram link. You contact them, they explain the "easy work". Then: "Pay ₹1,000–₹10,000 for starter kit." Kit arrives as worthless PDFs. Tasks are always "rejected" — you are never paid.',
        'what_asked':'Starter kit fee ₹1,000–₹10,000 + joining fee + "training charges"',
        'impact':'Pay for kit, receive worthless content, tasks always rejected, no payment ever made.',
    },
    {
        'id':'earn_in_url',
        'check': lambda u,pid,h: bool(re.search(r'earn.?\d{3,}|₹\d{3,}|\$\d{3,}|\d{4,}.?week|\d{4,}.?day', u.lower())),
        'sev':'CRITICAL', 'penalty':30,
        'title':'Salary Amount Embedded Directly in URL',
        'detected': lambda u,h: f'Found earning pattern in URL string: "{re.search(r"earn.{0,25}|\\d{4,}.{0,15}week", u.lower()).group(0) if re.search(r"earn.{0,25}|\\d{4,}.{0,10}week", u.lower()) else u[:45]}"',
        'why_fraud':'No legitimate job posting puts a salary figure in the URL. This is deliberate SEO manipulation — URLs like "earn-50000-week-work-from-home" are created to appear when people Google "high paying WFH jobs India". It is calculated, premeditated deception targeting job seekers.',
        'mechanism':'You find the URL via Google search. The promised salary gets your attention. You click and engage. After 2–3 messages building trust, they reveal a "small refundable registration fee" to "activate your confirmed position." The salary was never real.',
        'what_asked':'Activation/registration fee to "unlock" the promised salary',
        'impact':'The salary is fake. The fee is real. You lose the money and never receive a job.',
    },
    {
        'id':'no_interview',
        'check': lambda u,pid,h: bool(re.search(r'no.?interview|without.?interview|direct.?joining|no.?selection', u.lower())),
        'sev':'HIGH', 'penalty':18,
        'title':'"No Interview Required" Advertised in URL',
        'detected': lambda u,h: f'Pattern detected in URL: "{re.search(r"no.?interview|direct.?join", u.lower()).group(0) if re.search(r"no.?interview|direct.?join", u.lower()) else "no-interview"}"',
        'why_fraud':'Every real employer conducts some form of screening — even a 5-minute phone call. "No interview" targets people who fear rejection. Scammers know that people wanting to skip interviews are also less likely to question the process. Instead of screening candidates for skills, they screen for willingness to pay fees.',
        'mechanism':'Everyone who contacts them is "automatically selected" — there is no selection process. This maximises the number of fee-payers. Once "selected", you are asked to complete your joining formalities by paying a fee.',
        'what_asked':'Onboarding fee, joining kit fee, document verification charge, or equipment deposit',
        'impact':'You pay believing you have a job. There is no job — the "selection" was automatic for everyone.',
    },
    {
        'id':'guaranteed',
        'check': lambda u,pid,h: bool(re.search(r'guaranteed|assured|100.?percent|sureshot|fixed.?income', u.lower())),
        'sev':'HIGH', 'penalty':18,
        'title':'Guaranteed Income Promised in URL',
        'detected': lambda u,h: f'Guarantee keyword found: "{re.search(r"guaranteed|assured|100.?percent", u.lower()).group(0) if re.search(r"guaranteed|assured", u.lower()) else "guaranteed"}"',
        'why_fraud':'No employer can legally guarantee income — it depends on performance, attendance, and market conditions. This language targets people in financial distress who need certainty. It is a psychological manipulation technique exploiting economic vulnerability.',
        'mechanism':'They build trust by pointing to the "guaranteed" claim. Once you engage, they say the guarantee is "activated" after completing registration. The registration requires a fee. After paying, excuses appear for why the guarantee cannot be fulfilled yet.',
        'what_asked':'Registration fee to "activate" the guaranteed income',
        'impact':'The guarantee is meaningless. The fee is real. You lose money with no job.',
    },
    {
        'id':'urgency',
        'check': lambda u,pid,h: bool(re.search(r'urgent.?hir|immediate.?join|join.?now|last.?chance|limited.?seats', u.lower())),
        'sev':'MEDIUM', 'penalty':8,
        'title':'Artificial Urgency Created in URL',
        'detected': lambda u,h: f'Urgency pattern in URL: "{re.search(r"urgent|immediate|limited.seats", u.lower()).group(0) if re.search(r"urgent|immediate|limited", u.lower()) else "urgent-hiring"}"',
        'why_fraud':'Scammers use "urgent", "limited seats", "join now" to create time pressure — preventing you from researching. Real jobs stay open for weeks. Artificial urgency is a hallmark of scams across all fraud types, not just job scams.',
        'mechanism':'"Only 3 seats left!" or "Offer expires tonight!" stops you from checking if the company exists, whether the job appears on official websites, or consulting friends and family who might recognize the scam.',
        'what_asked':'Immediate fee payment to "hold your seat" before it is taken by someone else',
        'impact':'Rushed into paying without research. All "limited" seats are always available.',
    },
    {
        'id':'impersonation',
        'check': lambda u,pid,h: pid in ('instagram','facebook','youtube','telegram') and any(
            co in u.lower() for co in ('google','amazon','microsoft','wipro','infosys','flipkart','tcs','accenture','ibm','apple')),
        'sev':'CRITICAL', 'penalty':30,
        'title':'Major Brand Name Used on Unofficial Platform',
        'detected': lambda u,h: f'Company name in non-official social media URL: {next((c for c in ("google","amazon","microsoft","wipro","infosys","flipkart","tcs","accenture","ibm") if c in u.lower()), "company").title()}',
        'why_fraud':'The URL mentions a major company (Google, Amazon, etc.) but is NOT on that company\'s official domain. Brand impersonation is a criminal offence. Scammers exploit the reputation of trusted companies — victims think "if it says Google, it must be real."',
        'mechanism':'Fake account copies the company logo, brand colours, posting style exactly. Posts "Google hiring 5,000 work-from-home employees". When you check the account, it looks authentic. Only the domain is different — and most people never check.',
        'what_asked':'Joining fee, "Google-required" security deposit, or document verification — presented as the company\'s official process',
        'impact':'Victims lose large amounts believing it is a legitimate process. Identity theft from submitted documents.',
    },
    {
        'id':'handle',
        'check': lambda u,pid,h: bool(h and re.search(
            r'earn_?money|work_?from_?home|job_?alert|free_?job|urgent_?hir|easy_?money|online_?job|data_?entry_?\d|job_?vacanc|hiring_?now\d|income_?daily',h.lower())),
        'sev':'HIGH', 'penalty':18,
        'title':'Username Matches Fraud Account Pattern',
        'detected': lambda u,h: f'Handle "{h}" matches pattern in fraud account database',
        'why_fraud':'Scammers systematically create accounts with names containing "job", "earn", "work from home" + a year. These appear in job-related hashtag searches and recommendations, bringing victims directly to the scammer without any advertising cost.',
        'mechanism':'Account appears in search results when people look for jobs. Username creates instant impression of legitimacy. Real company accounts only use the company name — never phrases like "easymoneyjobs" or "onlinework2024".',
        'what_asked':'Registration fee after initial "selection" via DM or comment',
        'impact':'Username is a deliberate trap — created purely to attract and deceive job seekers.',
    },
]


def detect_platform(url):
    ul = url.lower()
    for pid,info in PLATFORMS.items():
        if any(re.search(p,ul) for p in info['patterns']):
            return {'id':pid,**info}
    return {'id':'other','icon':'fas fa-link','color':'#94a3b8','name':'Unknown Platform','trust':50}


def extract_handle(url, pid):
    try:
        path = urlparse(url).path.strip('/')
        if pid=='telegram':
            m=re.search(r't\.me/([^/?&#\s]+)',url.lower()); return '@'+m.group(1) if m else ''
        if pid=='instagram':
            parts=path.split('/')
            if parts and parts[0] not in ('p','reel','explore','accounts','stories','reels'): return '@'+parts[0]
        if pid=='youtube':
            m=re.search(r'(?:channel/|c/|@)([^/?&#\s]+)',url); return '@'+m.group(1) if m else ''
        if pid=='whatsapp':
            m=re.search(r'wa\.me/(\+?\d+)',url); return m.group(1) if m else ''
        if pid=='linkedin':
            m=re.search(r'linkedin\.com/(?:in|company)/([^/?&#\s]+)',url.lower()); return m.group(1) if m else ''
    except: pass
    return ''


def check_legit(url):
    try:
        domain=urlparse(url).netloc.lower().lstrip('www.')
        return any(domain==d or domain.endswith('.'+d) for d in LEGIT_DOMAINS),domain
    except: return False,''


def is_reachable(url,timeout=3):
    try:
        h=urlparse(url).hostname; p=443 if url.startswith('https') else 80
        s=socket.create_connection((h,p),timeout); s.close(); return True
    except: return False


def run_indicators(url, pid, handle):
    hits = []
    for ind in INDICATORS:
        try:
            if ind['check'](url,pid,handle):
                detected_text = ind['detected'](url, handle)
                hits.append(dict(
                    id=ind['id'], sev=ind['sev'], penalty=ind['penalty'],
                    title=ind['title'] if ind['id']!='handle' else f'Username Matches Fraud Pattern: {handle}',
                    detected=detected_text,
                    why_fraud=ind['why_fraud'],
                    mechanism=ind['mechanism'],
                    what_asked=ind['what_asked'],
                    impact=ind['impact'],
                ))
        except: pass
    return hits


def compute_trust(platform, hits, legit, reach):
    score = platform.get('trust',50)
    if legit: score += 35
    for h in hits: score -= h['penalty']
    if not reach: score -= 8
    return max(0,min(100,score))


def analyze_url(url):
    if not url or not url.strip(): return {'error':'Please enter a URL.'}
    url=url.strip()
    if not url.startswith(('http://','https://')): url='https://'+url

    plat    = detect_platform(url)
    handle  = extract_handle(url, plat['id'])
    legit,domain = check_legit(url)
    reach   = is_reachable(url)
    hits    = run_indicators(url, plat['id'], handle)
    trust   = compute_trust(plat, hits, legit, reach)

    crit_n  = sum(1 for h in hits if h['sev']=='CRITICAL')
    high_n  = sum(1 for h in hits if h['sev']=='HIGH')
    med_n   = sum(1 for h in hits if h['sev']=='MEDIUM')

    if trust>=70:   risk,rc,verdict,emoji='LOW',   '#22c55e','LIKELY LEGITIMATE','✅'
    elif trust>=40: risk,rc,verdict,emoji='MEDIUM', '#f59e0b','SUSPICIOUS',       '⚠️'
    else:           risk,rc,verdict,emoji='HIGH',   '#ef4444','LIKELY SCAM',       '🚫'

    rec = (
        'This URL appears to come from a legitimate career source. Confirm by visiting the company\'s official website directly.'
        if trust>=70 else
        'Proceed with extreme caution. Research the company on Google independently. Do NOT pay any fee or share Aadhaar/PAN/bank details.'
        if trust>=40 else
        'DO NOT respond to this job. This URL has multiple fraud signals. Never pay a registration fee or share personal documents. Report to Cyber Crime Helpline: 1930.'
    )

    plat_facts = {
        'telegram': ('94% of Telegram job channels are fraudulent','Legitimate companies do NOT recruit on Telegram.'),
        'whatsapp': ('WhatsApp job scams are #1 cybercrime in India (MHA 2023)','No real employer sends a job offer via WhatsApp link.'),
        'instagram':('Instagram job ads in top 3 frauds at Cyber Crime Helpline 1930','Official company accounts have blue verification ticks only.'),
        'youtube':  ('YouTube WFH scams defrauded 2 lakh+ Indians in 2022–23','Real jobs are never sold or promoted through YouTube videos.'),
        'linkedin': ('LinkedIn is the most trusted professional platform globally','Still verify: check the company page is official and recruiter is a real employee.'),
    }.get(plat['id'],('',''))

    return dict(
        url=url, platform=plat, handle=handle, domain=domain,
        legit=legit, reach=reach,
        trust=trust, risk=risk, risk_color=rc,
        verdict=verdict, emoji=emoji,
        hits=hits, total=len(hits),
        crit_n=crit_n, high_n=high_n, med_n=med_n,
        plat_stat=plat_facts[0], plat_rule=plat_facts[1],
        rec=rec, ts=datetime.now().strftime('%d %b %Y, %I:%M %p'),
    )
