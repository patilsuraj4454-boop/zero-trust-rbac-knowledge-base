"""Sample users and documents.

Every document carries explicit ``allowed_roles`` metadata. Note the
deliberate zero-trust cases: ``hr-grievance-notes`` does not list ``admin``,
so even an administrator is denied -- access is granted by the metadata,
never assumed from seniority.
"""
from __future__ import annotations

from .models import Document, Principal

# username -> registered principal. A caller must present the exact role
# registered here; claiming a different role is treated as spoofing.
USERS: dict[str, Principal] = {
    "priya": Principal("priya", "admin", "executive"),
    "alice": Principal("alice", "hr", "people"),
    "bob": Principal("bob", "finance", "finance"),
    "carol": Principal("carol", "engineer", "engineering"),
    "dave": Principal("dave", "employee", "operations"),
    "eve": Principal("eve", "guest", "external"),
}

_ALL_STAFF = frozenset({"admin", "hr", "finance", "engineer", "employee"})

DOCUMENTS: list[Document] = [
    Document(
        doc_id="employee-handbook",
        title="Employee Handbook",
        body=(
            "Welcome to the company. Working hours are 9:30 to 18:30 IST, "
            "Monday to Friday. The office is closed on public holidays. "
            "For general questions contact the front desk at "
            "frontdesk@example.com or +91 98220 11223."
        ),
        allowed_roles=_ALL_STAFF | {"guest"},
        department="general",
        classification="public",
    ),
    Document(
        doc_id="leave-policy",
        title="Leave and Holidays Policy",
        body=(
            "Employees receive 24 days of paid leave per year plus 12 public "
            "holidays. Sick leave requires a medical certificate after three "
            "consecutive days. Leave requests go through the HR portal at "
            "least five working days in advance."
        ),
        allowed_roles=_ALL_STAFF,
        department="people",
        classification="internal",
    ),
    Document(
        doc_id="onboarding-guide",
        title="New Joiner Onboarding Guide",
        body=(
            "On day one, collect your laptop from IT, activate your email "
            "account, and meet your buddy. Week one covers product training, "
            "security awareness, and introductions to your team."
        ),
        allowed_roles=_ALL_STAFF,
        department="people",
        classification="internal",
    ),
    Document(
        doc_id="salary-bands-2026",
        title="Salary Bands and Compensation Structure 2026",
        body=(
            "Confidential compensation bands: L3 engineer salary range is "
            "INR 12-18 LPA, L4 is INR 18-28 LPA, L5 is INR 28-42 LPA. "
            "Example record: R. Sharma, PAN ABCDE1234F, Aadhaar "
            "2345 6789 0123, email r.sharma@example.com, phone "
            "+91 98765 43210, current salary INR 24 LPA."
        ),
        allowed_roles=frozenset({"hr", "finance", "admin"}),
        department="finance",
        classification="restricted",
    ),
    Document(
        doc_id="hr-grievance-notes",
        title="HR Grievance Case Notes",
        body=(
            "Restricted case notes for ongoing employee grievance matters. "
            "Complainant contact: grievance.case@example.com, phone "
            "98123 45678, Aadhaar 3456 7890 1234. Access is limited to the "
            "people team handling the case."
        ),
        allowed_roles=frozenset({"hr"}),
        department="people",
        classification="restricted",
    ),
    Document(
        doc_id="product-roadmap",
        title="Product Roadmap Q1-Q2",
        body=(
            "Engineering roadmap: ship the offline sync engine in Q1, then "
            "the reporting dashboard and mobile app rewrite in Q2. "
            "Architecture reviews happen every second Friday."
        ),
        allowed_roles=frozenset({"engineer", "admin"}),
        department="engineering",
        classification="confidential",
    ),
    Document(
        doc_id="incident-runbook",
        title="Production Incident Runbook",
        body=(
            "For a production outage, page the on-call engineer, open an "
            "incident channel, and follow the rollback checklist. Database "
            "failover takes about ten minutes. Escalation phone: "
            "022-4890-1234."
        ),
        allowed_roles=frozenset({"engineer", "admin"}),
        department="engineering",
        classification="internal",
    ),
    Document(
        doc_id="customer-contracts",
        title="Customer Contracts and Billing Terms",
        body=(
            "Enterprise contract register. Acme Retail billing contact "
            "billing@acme.example, PAN PQRSX6789K, phone +91 90040 55667. "
            "Standard payment terms are net 30 days with a 2 percent late fee."
        ),
        allowed_roles=frozenset({"finance", "admin"}),
        department="finance",
        classification="confidential",
    ),
    Document(
        doc_id="exec-strategy",
        title="Executive Strategy and Acquisition Plans",
        body=(
            "Board-level strategy: evaluate two acquisition targets this "
            "year, expand into Southeast Asia, and keep twelve months of "
            "operating runway in reserve at all times."
        ),
        allowed_roles=frozenset({"admin"}),
        department="executive",
        classification="restricted",
    ),
    Document(
        doc_id="expense-policy",
        title="Travel and Expense Reimbursement Policy",
        body=(
            "Submit expense claims within 30 days with receipts. Domestic "
            "travel is reimbursed at actuals for flights booked seven days "
            "ahead. Finance approves claims every Friday."
        ),
        allowed_roles=_ALL_STAFF,
        department="finance",
        classification="internal",
    ),
]
