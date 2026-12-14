import os, pandas as pd, numpy as np

BASE     = os.path.dirname(os.path.dirname(__file__))
CSV_PATH = os.path.join(BASE, 'dataset', 'jobs.csv')

SEED_REAL = [
    ("Software Engineer","Wipro Technologies","Bengaluru, KA",
     "Seeking experienced Software Engineer to design scalable applications. Collaborate in code reviews and system design. Competitive benefits.",
     "B.Tech CS/IT. 2+ years Python/Java. REST APIs, Git, Agile.","₹6–10 LPA","https://www.wipro.com/careers","company_website"),
    ("Data Analyst","Infosys Ltd","Hyderabad, TG",
     "Analyse large datasets to find trends and build dashboards for business insights and management reporting.",
     "B.Sc Statistics or CS. SQL, Python, Tableau. 1–3 years.","₹5–8 LPA","https://www.infosys.com/careers","company_website"),
    ("HR Coordinator","Accenture India","Mumbai, MH",
     "Support HR operations: recruitment, onboarding, employee engagement and HRIS record maintenance.",
     "MBA HR. MS Office. Strong communication skills.","₹4–6 LPA","https://www.accenture.com/in-en/careers","company_website"),
    ("DevOps Engineer","Amazon India","Bengaluru, KA",
     "Design CI/CD pipelines, monitor cloud infrastructure, automate deployment with Terraform and Ansible.",
     "B.Tech CS. AWS certified. Docker, Kubernetes, Jenkins. 3+ years.","₹12–20 LPA","https://www.amazon.jobs/en/","company_website"),
    ("Python Developer","Freshworks","Chennai, TN",
     "Build backend APIs with Python FastAPI/Django. Write unit tests and participate in architecture discussions.",
     "2+ years Python. FastAPI/Django, PostgreSQL, Redis, Docker.","₹8–15 LPA","https://www.freshworks.com/company/careers/","company_website"),
    ("Product Manager","Paytm","Noida, UP",
     "Own product roadmap, define KPIs, collaborate with engineering and design teams to ship features.",
     "MBA or Engineering. 3+ years PM. Data-driven decision making.","₹15–25 LPA","https://paytm.com/about-us/careers","company_website"),
    ("UI/UX Designer","Flipkart","Bengaluru, KA",
     "Design user experiences for mobile and web. Conduct user research and create Figma prototypes.",
     "Design degree. Figma/Adobe XD. 2+ years UX portfolio.","₹8–14 LPA","https://www.flipkartcareers.com/","company_website"),
    ("Business Analyst","Cognizant","Pune, MH",
     "Gather requirements from stakeholders and bridge the gap between business needs and technology.",
     "3+ years BA experience. JIRA, Confluence, Agile/Scrum.","₹7–12 LPA","https://careers.cognizant.com/","company_website"),
    ("Data Scientist","Microsoft India","Hyderabad, TG",
     "Develop ML models to drive business decisions. Work with Azure ML and large-scale data infrastructure.",
     "M.Tech CS/Statistics. Python, TensorFlow, Azure ML. 3+ years.","₹18–28 LPA","https://careers.microsoft.com/","company_website"),
    ("Marketing Manager","Zomato","Delhi NCR",
     "Lead marketing campaigns across digital and traditional channels. Manage brand strategy and team.",
     "MBA Marketing. 4+ years. Google Ads, Meta Ads, SEO tools.","₹10–16 LPA","https://www.zomato.com/careers","company_website"),
    ("Network Engineer","HCL Technologies","Noida, UP",
     "Maintain enterprise network infrastructure. Monitor uptime and implement security policies.",
     "B.Tech IT. CCNA/CCNP. 3+ years TCP/IP, BGP, VPN.","₹6–11 LPA","https://www.hcltech.com/careers","company_website"),
    ("Content Writer","Byju's","Bengaluru, KA",
     "Create engaging educational content for web and app. Research topics and write SEO-optimised articles.",
     "Bachelor's English/Journalism. Excellent writing. Portfolio required.","₹3–5 LPA","https://byjus.com/careers/","company_website"),
]

SEED_FAKE = [
    ("Work From Home – Earn ₹50,000/Week URGENT!","","Remote",
     "URGENT HIRING! Earn ₹50,000 per week working from home. No experience needed. No interview. Pay ₹500 registration fee and send bank account details and Aadhaar to start immediately. Guaranteed income!",
     "No experience. No qualifications. Just a phone.","₹50,000/week guaranteed","https://t.me/earnmoneynow2024","telegram"),
    ("Data Entry ₹1500/day – Start Today","","Work From Home",
     "Simple data entry work from home. Earn ₹1500 per day without targets. Pay ₹499 activation fee to receive starter kit. 10,000 workers earning daily.",
     "Basic computer. Age 18–60. No degree required.","₹1500/day","https://www.instagram.com/p/easymoneyjobs/","instagram"),
    ("Online Typing ₹800/Hour NO INTERVIEW","","Work From Home",
     "Urgently need online typists. Earn ₹800 per hour! No office visit. No interview. Pay ₹999 activation fee. Submit Aadhaar and bank account details with IFSC for salary.",
     "Basic typing. Submit Aadhaar and bank details.","₹800/hour","https://www.youtube.com/watch?v=fakejobs123","youtube"),
    ("Google Data Entry – ₹30,000/Month No Interview","Google India Jobs Portal","Remote",
     "Google urgently hiring data entry operators. Salary ₹30,000 per month. No test, no interview. Pay ₹1500 refundable deposit via UPI. Submit PAN, Aadhaar and bank account details immediately.",
     "10th pass minimum. Submit all documents with IFSC.","₹30,000/month","https://www.instagram.com/googleindiacareers_official/","instagram"),
    ("Chat Support Executive ₹45000 No Interview","","Work From Home",
     "Immediate hiring online chat support. No voice calls. Salary ₹45,000 per month. No interview. Pay ₹2500 confirmation fee. Submit Aadhaar and bank account with IFSC.",
     "No experience. 12th pass. Submit all personal documents.","₹45,000/month","https://t.me/workfromhomejobs_india","telegram"),
    ("YouTube Reviewer – Amazon – $800/Week","Amazon Careers Official","Remote",
     "Amazon hiring YouTube reviewers. Watch videos 3 hours daily earn $800 weekly. Pay $50 registration via Bitcoin to unlock portal. Earnings start immediately.",
     "Pay $50 activation via Western Union or Bitcoin.","$800/week","https://www.youtube.com/watch?v=amazonjobsscam","youtube"),
    ("Ad Posting Job ₹500 Per Ad – Urgent","","Online Remote",
     "Earn ₹500 for every ad you post on Facebook Instagram WhatsApp! Work from home no targets. Pay ₹1200 registration to get login. Salary paid every Friday.",
     "Smartphone with social media. ₹1200 registration mandatory.","₹500 per ad","https://www.instagram.com/adpostingjob_official/","instagram"),
    ("Easy Form Filling ₹25 Per Form","","Home Based",
     "Fill simple online forms earn ₹25 per form. Fill 100 per day earn ₹2500 daily. Pay one-time ₹2000 activation to receive software. Refundable after 30 days.",
     "Basic phone or laptop. ₹2000 registration mandatory.","₹2500/day","https://wa.me/+919876543210","whatsapp"),
    ("Reseller Job – Earn ₹1 Lakh/Month","","Any Location",
     "Become reseller earn unlimited income! Starter kit ₹3999. Sell herbal products on WhatsApp. Earn 60% commission. 1 lakh resellers earning lakhs monthly.",
     "No experience. WhatsApp required. Kit purchase mandatory.","₹1 Lakh+/month","https://t.me/resellernetwork_official","telegram"),
    ("Mystery Shopper – Earn $500 Weekly","","Remote",
     "You have been selected as mystery shopper. Earn $500 weekly! We send $2000 cheque, deposit it and wire $800 back for training materials. Keep rest as advance salary.",
     "No experience. No interview. Must have bank account.","$500/week + bonus","https://t.me/mysteryshopperusa","telegram"),
]


def generate_dataset():
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    rows = []
    for i,(t,c,l,d,r,s,url,plat) in enumerate(SEED_REAL):
        rows.append(dict(job_id=i+1,title=t,company_profile=c,location=l,
                         description=d,requirements=r,salary_range=s,
                         source_url=url,platform=plat,fraudulent=0))
    for i,(t,c,l,d,r,s,url,plat) in enumerate(SEED_FAKE):
        rows.append(dict(job_id=len(SEED_REAL)+i+1,title=t,company_profile=c,
                         location=l,description=d,requirements=r,salary_range=s,
                         source_url=url,platform=plat,fraudulent=1))
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    return df


def load_dataset():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        for col in ('fraudulent','label','fake','is_fake','target'):
            if col in df.columns:
                df['fraudulent'] = pd.to_numeric(df[col],errors='coerce').fillna(0).astype(int)
                break
        if 'fraudulent' not in df.columns:
            df['fraudulent'] = 0
        return df
    return generate_dataset()


def get_stats(df):
    total=len(df); fake=int(df['fraudulent'].sum()); real=total-fake
    return dict(total=total,fake=fake,real=real,
                fake_pct=round(fake/max(total,1)*100,1),
                real_pct=round(real/max(total,1)*100,1),
                columns=list(df.columns),
                preview=df.fillna('').head(6).to_dict(orient='records'))
