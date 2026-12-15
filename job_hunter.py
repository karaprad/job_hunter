import hashlib
import json
import os
import smtplib
from datetime import date
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List

import gspread
import requests
from google.oauth2.service_account import Credentials
from openai import OpenAI
from pydantic import BaseModel, Field

MODEL_NAME = "gpt-5-mini"
MAX_SEARCHES_PER_USER = 4
MIN_SCORE_TO_EMAIL = 7


class JobVerification(BaseModel):
    score: int = Field(ge=1, le=10, description="Fit score from 1 (poor) to 10 (perfect)")
    reason: str = Field(description="One short sentence explaining the score")


def get_sheet_client() -> gspread.Spreadsheet:
    sa_raw = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]
    sheet_id = os.environ["GOOGLE_SHEET_ID"]
    creds = Credentials.from_service_account_info(
        json.loads(sa_raw),
        scopes=[
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ],
    )
    return gspread.authorize(creds).open_by_key(sheet_id)


def make_job_id(link: str) -> str:
    return hashlib.md5(link.strip().encode("utf-8")).hexdigest()[:12]


def search_city_jobs(job_title: str, city: str) -> list[dict]:
    resp = requests.get(
        "https://serpapi.com/search.json",
        params={
            "engine": "google_jobs",
            "q": job_title,
            "location": city,
            "gl": "in",
            "hl": "en",
            "api_key": os.environ["SERPAPI_API_KEY"],
        },
        timeout=30,
    )
    resp.raise_for_status()
    results = resp.json().get("jobs_results", [])[:10]
    trimmed = []
    for j in results:
        apply_link = ""
        options = j.get("apply_options") or []
        if options and isinstance(options, list):
            apply_link = options[0].get("link", "")
        trimmed.append(
            {
                "title": j.get("title", ""),
                "company": j.get("company_name", ""),
                "location": j.get("location", ""),
                "via": j.get("via", ""),
                "posted": (j.get("detected_extensions") or {}).get("posted_at", ""),
                "link": apply_link or j.get("share_link", ""),
            }
        )
    return trimmed


def search_remote_jobs(keyword: str) -> list[dict]:
    resp = requests.get(
        "https://jobicy.com/api/v2/remote-jobs",
        params={"count": 10, "tag": keyword},
        timeout=30,
    )
    resp.raise_for_status()
    jobs = resp.json().get("jobs", [])[:10]
    return [
        {
            "title": j.get("jobTitle", ""),
            "company": j.get("companyName", ""),
            "location": j.get("jobGeo", ""),
            "level": j.get("jobLevel", ""),
            "excerpt": (j.get("jobExcerpt") or "")[:200],
            "link": j.get("url", ""),
        }
        for j in jobs
    ]


def run_hunter_for_user(
    client: OpenAI,
    user: dict,
    existing_job_ids: set[str],
    jobs_ws: gspread.Worksheet,
) -> None:
    searches_used = 0
    saved_count = 0
    today_str = date.today().isoformat()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_city_jobs",
                "description": "Search Google Jobs for a specific role in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_title": {"type": "string"},
                        "city": {"type": "string"},
                    },
                    "required": ["job_title", "city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_remote_jobs",
                "description": "Search remote jobs by a single skill or role keyword.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {"type": "string"},
                    },
                    "required": ["keyword"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_job",
                "description": "Save a single matching job to the tracker if not already saved.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "company": {"type": "string"},
                        "location": {"type": "string"},
                        "link": {"type": "string"},
                        "why_it_fits": {"type": "string"},
                    },
                    "required": ["title", "company", "location", "link", "why_it_fits"],
                },
            },
        },
    ]

    system_prompt = f"""
You are a job hunter assisting {user.get("name", "a candidate")}.
Find up to 5 NEW jobs that genuinely fit their resume and preferences.
Rules:
- Use at most {MAX_SEARCHES_PER_USER} search calls total (search_city_jobs and/or search_remote_jobs).
- Only search city jobs if a target city is specified; only search remote jobs if remote_ok is true.
- Skip remote roles not open to candidates in India unless the resume specifies another region.
- Skip roles requiring drastically more experience than the resume shows.
- Call save_job once per strong match, with a concise one-line why_it_fits note.
- Already saved job_ids for this user (do not save again): {sorted(existing_job_ids)}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Today is {today_str}.\n"
                f"Target City: {user.get('city', '')}\n"
                f"Remote OK: {user.get('remote_ok', '')}\n"
                f"Target Roles: {user.get('roles', '')}\n"
                f"Resume:\n{user.get('resume', '')}"
            ),
        },
    ]

    for _ in range(20):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        messages.append(msg.model_dump())

        if not msg.tool_calls:
            break

        for call in msg.tool_calls:
            fn_name = call.function.name
            args = json.loads(call.function.arguments or "{}")

            if fn_name == "search_city_jobs":
                if searches_used >= MAX_SEARCHES_PER_USER:
                    result = {"error": "Search limit reached for this run."}
                else:
                    searches_used += 1
                    result = search_city_jobs(args["job_title"], args["city"])

            elif fn_name == "search_remote_jobs":
                if searches_used >= MAX_SEARCHES_PER_USER:
                    result = {"error": "Search limit reached for this run."}
                else:
                    searches_used += 1
                    result = search_remote_jobs(args["keyword"])

            elif fn_name == "save_job":
                link = args.get("link", "").strip()
                jid = make_job_id(link or f"{args.get('title')}-{args.get('company')}")
                if jid in existing_job_ids or saved_count >= 5:
                    result = {"saved": False, "reason": "Duplicate or daily save cap reached."}
                else:
                    user_id = str(user["user_id"])
                    record_id = f"{user_id}_{jid}"
                    jobs_ws.append_row(
                        [
                            record_id,
                            user_id,
                            jid,
                            today_str,
                            args.get("title", ""),
                            args.get("company", ""),
                            args.get("location", ""),
                            link,
                            args.get("why_it_fits", ""),
                            "",
                            "",
                            "new",
                        ]
                    )
                    existing_job_ids.add(jid)
                    saved_count += 1
                    result = {"saved": True, "job_id": jid}
            else:
                result = {"error": "Unknown tool"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )


def send_email_digest(to_email: str, user_name: str, jobs: List[dict]) -> None:
    if not jobs:
        return

    rows_html = "".join(
        f"""
        <tr>
          <td style="padding:8px;border:1px solid #ddd;"><strong>{j['title']}</strong><br>{j['company']}</td>
          <td style="padding:8px;border:1px solid #ddd;">{j['location']}</td>
          <td style="padding:8px;border:1px solid #ddd;">{j['score']}/10</td>
          <td style="padding:8px;border:1px solid #ddd;">{j['verifier_note']}</td>
          <td style="padding:8px;border:1px solid #ddd;"><a href="{j['link']}">Apply / View</a></td>
        </tr>
        """
        for j in jobs
    )

    html_body = f"""
    <p>Hi {user_name or 'there'},</p>
    <p>Here are your top matching roles today (scored {MIN_SCORE_TO_EMAIL}/10 or higher):</p>
    <table style="border-collapse:collapse;width:100%;font-family:Arial,sans-serif;font-size:14px;">
      <thead>
        <tr style="background:#f4f4f4;text-align:left;">
          <th style="padding:8px;border:1px solid #ddd;">Role &amp; Company</th>
          <th style="padding:8px;border:1px solid #ddd;">Location</th>
          <th style="padding:8px;border:1px solid #ddd;">Score</th>
          <th style="padding:8px;border:1px solid #ddd;">Why It Fits</th>
          <th style="padding:8px;border:1px solid #ddd;">Link</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
    """

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Your Daily Job Matches ({len(jobs)} new roles)"
    msg["From"] = os.environ["SENDER_EMAIL"]
    msg["To"] = to_email
    msg.attach(MIMEText(html_body, "html"))

    with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587"))) as server:
        server.starttls()
        server.login(os.environ["SMTP_USER"], os.environ["SMTP_APP_PASSWORD"])
        server.send_message(msg)


def run_verifier_for_user(
    client: OpenAI,
    user: dict,
    jobs_ws: gspread.Worksheet,
) -> None:
    user_id = str(user["user_id"])
    all_rows = jobs_ws.get_all_records()

    # Map record_id -> 1-based row index in Google Sheet
    row_index_by_record_id = {}
    for idx, row in enumerate(all_rows, start=2):
        rec_id = str(row.get("record_id", ""))
        if rec_id:
            row_index_by_record_id[rec_id] = idx

    new_jobs = [
        r for r in all_rows
        if str(r.get("user_id", "")) == user_id and str(r.get("status", "")).strip().lower() == "new"
    ]
    if not new_jobs:
        return

    emailable = []
    updates = []

    for job in new_jobs:
        prompt = f"""
Evaluate how well this job fits the candidate's resume.
Be strict: give a score of {MIN_SCORE_TO_EMAIL} or above only if you genuinely recommend applying.

RESUME:
{user.get("resume", "")}

JOB:
Title: {job.get("title", "")}
Company: {job.get("company", "")}
Location: {job.get("location", "")}
Hunter Note: {job.get("why_it_fits", "")}
""".strip()

        parsed_resp = client.beta.chat.completions.parse(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format=JobVerification,
        )
        verdict = parsed_resp.choices[0].message.parsed
        score = verdict.score
        reason = verdict.reason

        if score >= MIN_SCORE_TO_EMAIL:
            emailable.append(
                {
                    "title": job.get("title", ""),
                    "company": job.get("company", ""),
                    "location": job.get("location", ""),
                    "link": job.get("link", ""),
                    "score": score,
                    "verifier_note": reason,
                }
            )
            updates.append((job, score, reason, "pending_email"))
        else:
            updates.append((job, score, reason, "skipped"))

    if emailable and user.get("email"):
        send_email_digest(user["email"], user.get("name", ""), emailable)
        final_status_for_good = "emailed"
    else:
        final_status_for_good = "new"  # Keep as 'new' if email wasn't sent

    for job, score, reason, status in updates:
        status_to_write = final_status_for_good if status == "pending_email" else status
        rec_id = f"{user_id}_{job.get('job_id', '')}"
        row_num = row_index_by_record_id.get(rec_id)
        if row_num:
            # Columns J=10 (score), K=11 (verifier_note), L=12 (status)
            jobs_ws.update(f"J{row_num}:L{row_num}", [[score, reason, status_to_write]])


def main() -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    sheet = get_sheet_client()
    subscribers_ws = sheet.worksheet("Subscribers")
    jobs_ws = sheet.worksheet("Jobs")

    subscribers = [
        s for s in subscribers_ws.get_all_records()
        if str(s.get("active", "TRUE")).strip().upper() in ("TRUE", "1", "YES")
    ]
    existing_jobs = jobs_ws.get_all_records()

    for user in subscribers:
        uid = str(user.get("user_id", "")).strip()
        if not uid:
            continue
        user_job_ids = {
            str(r.get("job_id", ""))
            for r in existing_jobs
            if str(r.get("user_id", "")) == uid and r.get("job_id")
        }
        run_hunter_for_user(client, user, user_job_ids, jobs_ws)
        run_verifier_for_user(client, user, jobs_ws)


if __name__ == "__main__":
    main()
