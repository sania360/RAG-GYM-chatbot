"""
generate_sample_pdfs.py
========================
Generates sample gym-business PDF documents used to test the RAG chatbot.
Run this once to (re)create the sample knowledge base PDFs in ./data/.

Usage:
    python data/generate_sample_pdfs.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    ListFlowable,
    ListItem,
)

OUTPUT_DIR = Path(__file__).parent
styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "GymTitle", parent=styles["Title"], textColor=colors.HexColor("#dd2476")
)
heading_style = ParagraphStyle(
    "GymHeading", parent=styles["Heading2"], textColor=colors.HexColor("#333333"),
    spaceBefore=14, spaceAfter=6,
)
body_style = ParagraphStyle("GymBody", parent=styles["Normal"], fontSize=10.5, leading=15)


def make_doc(filename: str):
    path = OUTPUT_DIR / filename
    return SimpleDocTemplate(
        str(path), pagesize=letter,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
    )


def bullets(items):
    return ListFlowable(
        [ListItem(Paragraph(item, body_style), bulletColor=colors.HexColor("#dd2476")) for item in items],
        bulletType="bullet",
    )


# ------------------------------------------------------------------------------
# 1. Gym Pricing
# ------------------------------------------------------------------------------
def build_pricing_pdf():
    doc = make_doc("gym_pricing.pdf")
    story = [
        Paragraph("IronCore Gym — Pricing & Membership Plans", title_style),
        Spacer(1, 12),
        Paragraph(
            "IronCore Gym offers flexible membership plans designed to fit every "
            "budget and fitness goal. Below is a complete breakdown of our current pricing.",
            body_style,
        ),
        Spacer(1, 16),
        Paragraph("Monthly Membership", heading_style),
        Paragraph(
            "The Monthly Membership costs $49.99 per month, billed on the same date "
            "each month. It includes full access to the cardio area, weight training "
            "floor, and two group classes per week. There is a one-time registration "
            "fee of $25 for new members. Monthly members can cancel at any time with "
            "30 days' notice.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Annual Membership", heading_style),
        Paragraph(
            "The Annual Membership costs $479.88 per year (equivalent to $39.99/month), "
            "which represents a 20% savings compared to the monthly plan. The one-time "
            "registration fee is waived for annual members. Annual members receive "
            "unlimited group classes, one free personal training session per quarter, "
            "and a free gym bag on sign-up.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Student Discounts", heading_style),
        Paragraph(
            "Full-time students with a valid student ID receive a 15% discount on "
            "both monthly and annual memberships. The student monthly rate is $42.49 "
            "per month, and the student annual rate is $407.90 per year. Student "
            "discounts must be renewed each semester by presenting updated proof of "
            "enrollment at the front desk.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Pricing Summary Table", heading_style),
        Table(
            [
                ["Plan", "Price", "Registration Fee", "Notes"],
                ["Monthly", "$49.99/month", "$25 one-time", "Cancel anytime, 30-day notice"],
                ["Annual", "$479.88/year ($39.99/mo)", "Waived", "20% savings vs monthly"],
                ["Student Monthly", "$42.49/month", "$25 one-time", "Requires valid student ID"],
                ["Student Annual", "$407.90/year", "Waived", "Requires valid student ID"],
            ],
            colWidths=[1.4 * inch, 1.7 * inch, 1.4 * inch, 2 * inch],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dd2476")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f9")]),
            ]),
        ),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


# ------------------------------------------------------------------------------
# 2. Membership Policy
# ------------------------------------------------------------------------------
def build_policy_pdf():
    doc = make_doc("membership_policy.pdf")
    story = [
        Paragraph("IronCore Gym — Membership Policy", title_style),
        Spacer(1, 12),
        Paragraph(
            "This document outlines the policies governing cancellations, membership "
            "freezes, and guest passes at IronCore Gym.",
            body_style,
        ),
        Spacer(1, 16),
        Paragraph("Cancellation Policy", heading_style),
        Paragraph(
            "Members may cancel their membership at any time by submitting a written "
            "cancellation request at the front desk or by emailing "
            "cancel@ironcoregym.com. Monthly members must provide at least 30 days' "
            "notice before their next billing date. Annual members who cancel before "
            "the end of their contract term will be charged an early termination fee "
            "equal to 50% of the remaining months on the contract. No refunds are "
            "issued for partial months already billed.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Freezing Membership", heading_style),
        Paragraph(
            "Members can freeze their membership for medical reasons, travel, or "
            "financial hardship for a minimum of 1 month and a maximum of 3 "
            "consecutive months per calendar year. A freeze request must be submitted "
            "at least 7 days in advance. During a freeze, billing is reduced to a "
            "$5/month maintenance fee, and the freeze period is automatically added "
            "to the end of an annual contract term. Medical freezes require a doctor's "
            "note and are not subject to the 3-month annual cap.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Guest Passes", heading_style),
        Paragraph(
            "Each member receives 2 complimentary guest passes per month, allowing a "
            "friend or family member to use the facility for a single day, free of "
            "charge. Guests must sign a liability waiver at the front desk before "
            "entering. Guest passes cannot be combined or carried over to the "
            "following month. Non-members may also purchase a day pass directly for "
            "$20, valid for one visit only.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Code of Conduct", heading_style),
        bullets([
            "Re-rack all weights and equipment after use.",
            "Wipe down machines and benches after each use with provided sanitizing wipes.",
            "Wear closed-toe athletic shoes at all times on the gym floor.",
            "No outside personal training is permitted without prior written approval.",
        ]),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


# ------------------------------------------------------------------------------
# 3. Gym Services
# ------------------------------------------------------------------------------
def build_services_pdf():
    doc = make_doc("gym_services.pdf")
    story = [
        Paragraph("IronCore Gym — Services & Facilities", title_style),
        Spacer(1, 12),
        Paragraph(
            "IronCore Gym provides a full range of fitness services across a "
            "15,000 sq. ft. facility. Below is an overview of each service area.",
            body_style,
        ),
        Spacer(1, 16),
        Paragraph("Cardio Area", heading_style),
        Paragraph(
            "Our cardio area features 20 treadmills, 15 stationary bikes, 10 "
            "ellipticals, and 5 stair climbers, all equipped with personal touchscreen "
            "displays and charging ports. The cardio area is open during all regular "
            "gym hours and does not require reservations. Peak hours are typically "
            "6-8 AM and 5-7 PM on weekdays.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Weight Training", heading_style),
        Paragraph(
            "The weight training floor includes a full range of free weights from "
            "5 lbs to 100 lbs dumbbells, an Olympic lifting platform area with 3 power "
            "racks, and over 25 resistance machines covering every major muscle group. "
            "Certified staff are available on the floor during peak hours to assist "
            "with proper form and technique free of charge.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Group Classes", heading_style),
        Paragraph(
            "IronCore Gym offers over 30 group classes per week, including Yoga, "
            "HIIT, Spin, Zumba, Pilates, and Boxing Fundamentals. Classes are held in "
            "our dedicated 1,200 sq. ft. studio and typically run 45-60 minutes. "
            "Class schedules are posted weekly on the gym app and front desk board. "
            "Advance booking through the app is recommended as popular classes fill up "
            "quickly.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Personal Training", heading_style),
        Paragraph(
            "One-on-one personal training sessions are available with our certified "
            "trainers for $65 per 60-minute session, or as a discounted package of "
            "10 sessions for $550. Personal training packages must be used within 6 "
            "months of purchase. Sessions can be booked directly with a trainer or "
            "through the front desk.",
            body_style,
        ),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


# ------------------------------------------------------------------------------
# 4. Trainer Profiles (also used for "Personal Trainers" doc)
# ------------------------------------------------------------------------------
def build_trainers_pdf():
    doc = make_doc("trainer_profiles.pdf")
    story = [
        Paragraph("IronCore Gym — Trainer Profiles", title_style),
        Spacer(1, 12),
        Paragraph(
            "Meet our team of certified personal trainers. Each trainer specializes "
            "in different fitness disciplines and maintains their own working hours.",
            body_style,
        ),
        Spacer(1, 16),
        Table(
            [
                ["Trainer Name", "Specialization", "Working Hours"],
                ["Marcus Reed", "Strength & Powerlifting", "Mon-Fri, 6 AM - 2 PM"],
                ["Sophia Lin", "Yoga & Mobility", "Tue-Sat, 8 AM - 4 PM"],
                ["Diego Alvarez", "HIIT & Fat Loss", "Mon-Thu, 12 PM - 8 PM"],
                ["Priya Nair", "Pre/Postnatal Fitness", "Mon, Wed, Fri, 9 AM - 3 PM"],
                ["James O'Connor", "Sports Performance & Athletics", "Tue-Sat, 6 AM - 12 PM"],
                ["Aisha Bello", "Bodybuilding & Nutrition Coaching", "Wed-Sun, 1 PM - 9 PM"],
            ],
            colWidths=[1.8 * inch, 2.4 * inch, 2.3 * inch],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dd2476")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f9")]),
            ]),
        ),
        Spacer(1, 16),
        Paragraph("Trainer Bios", heading_style),
        Paragraph(
            "<b>Marcus Reed</b> is a certified strength and conditioning specialist "
            "(CSCS) with 12 years of experience coaching competitive powerlifters. "
            "He specializes in helping members safely increase their squat, bench, "
            "and deadlift numbers.",
            body_style,
        ),
        Spacer(1, 6),
        Paragraph(
            "<b>Sophia Lin</b> is a 500-hour registered yoga instructor (RYT-500) "
            "focused on improving flexibility, joint mobility, and injury prevention "
            "for members of all ages.",
            body_style,
        ),
        Spacer(1, 6),
        Paragraph(
            "<b>Diego Alvarez</b> designs high-intensity interval training programs "
            "aimed at maximizing fat loss and cardiovascular conditioning in short, "
            "efficient sessions.",
            body_style,
        ),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


# ------------------------------------------------------------------------------
# 5. Workout Plans
# ------------------------------------------------------------------------------
def build_workout_plans_pdf():
    doc = make_doc("workout_plans.pdf")
    story = [
        Paragraph("IronCore Gym — Sample Workout Plans", title_style),
        Spacer(1, 12),
        Paragraph(
            "Below are sample workout plans designed by our training staff for "
            "different fitness goals. Members should consult a trainer before "
            "starting any new program.",
            body_style,
        ),
        Spacer(1, 16),
        Paragraph("Beginner Full-Body Plan (3 days/week)", heading_style),
        bullets([
            "Day 1: Squats, push-ups, seated rows, plank — 3 sets of 10-12 reps",
            "Day 2: Rest or light cardio (20-minute walk or bike)",
            "Day 3: Deadlifts, dumbbell shoulder press, lat pulldown — 3 sets of 10 reps",
            "Day 4: Rest",
            "Day 5: Lunges, chest press, cable rows, core circuit — 3 sets of 10-12 reps",
        ]),
        Spacer(1, 10),
        Paragraph("Intermediate Strength Split (4 days/week)", heading_style),
        Paragraph(
            "This plan follows an upper/lower body split, alternating between upper "
            "body pressing and pulling movements and lower body squat and hinge "
            "patterns, with progressive overload tracked weekly by trainers.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Fat Loss HIIT Program (5 days/week)", heading_style),
        Paragraph(
            "Combines 20-minute HIIT circuits with 2 dedicated strength sessions per "
            "week. Circuits include kettlebell swings, battle ropes, box jumps, and "
            "burpees performed in 30-seconds-on, 15-seconds-off intervals for 20 "
            "minutes total.",
            body_style,
        ),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


# ------------------------------------------------------------------------------
# 6. Nutrition Services
# ------------------------------------------------------------------------------
def build_nutrition_pdf():
    doc = make_doc("nutrition_services.pdf")
    story = [
        Paragraph("IronCore Gym — Nutrition Services", title_style),
        Spacer(1, 12),
        Paragraph(
            "IronCore Gym partners with certified nutrition coaches to help members "
            "reach their body composition and performance goals.",
            body_style,
        ),
        Spacer(1, 16),
        Paragraph("Nutrition Consultation", heading_style),
        Paragraph(
            "A 45-minute initial nutrition consultation costs $75 and includes a "
            "full body composition scan, a review of current eating habits, and a "
            "personalized macro-nutrient target. Follow-up check-ins are available "
            "for $35 per session.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Monthly Coaching Packages", heading_style),
        Paragraph(
            "Members can enroll in ongoing monthly nutrition coaching for $149/month, "
            "which includes weekly check-ins, a custom meal plan updated bi-weekly, "
            "and direct messaging access to a coach via the gym app. This package "
            "can be bundled with Personal Training at a 10% combined discount.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Supplement Store", heading_style),
        Paragraph(
            "The front-desk supplement store carries protein powders, creatine, "
            "electrolyte mixes, and pre-workout supplements from trusted third-party "
            "brands. Members receive a 10% discount on all supplement purchases.",
            body_style,
        ),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


# ------------------------------------------------------------------------------
# 7. FAQ
# ------------------------------------------------------------------------------
def build_faq_pdf():
    doc = make_doc("faq.pdf")
    story = [
        Paragraph("IronCore Gym — Frequently Asked Questions", title_style),
        Spacer(1, 12),
        Paragraph("Parking", heading_style),
        Paragraph(
            "Free parking is available for all members in the gym's private lot, "
            "located directly behind the building, with 80 parking spots including "
            "4 accessible spaces near the main entrance. Overflow street parking is "
            "also available on weekdays after 6 PM.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Locker Rooms", heading_style),
        Paragraph(
            "IronCore Gym has separate men's and women's locker rooms, each equipped "
            "with showers, day-use lockers (bring your own lock), and complimentary "
            "towel service. Members may also rent a monthly private locker for "
            "$10/month at the front desk.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Gym Hours", heading_style),
        Paragraph(
            "IronCore Gym is open Monday through Friday from 5:00 AM to 11:00 PM, "
            "and Saturday and Sunday from 7:00 AM to 9:00 PM. Hours are extended to "
            "24/7 access for Annual members who opt into the Key Fob Access add-on "
            "for $15/month.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Childcare", heading_style),
        Paragraph(
            "Complimentary supervised childcare is available in our Kids Zone for "
            "children ages 2-10, Monday through Friday from 8 AM to 12 PM and 4 PM "
            "to 7 PM, for a maximum stay of 2 hours per visit.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Payment Methods", heading_style),
        Paragraph(
            "IronCore Gym accepts all major credit cards, debit cards, and ACH bank "
            "transfers for membership billing. Cash payments are accepted at the "
            "front desk for day passes and supplement purchases only.",
            body_style,
        ),
    ]
    doc.build(story)
    print(f"Created {doc.filename}")


if __name__ == "__main__":
    build_pricing_pdf()
    build_policy_pdf()
    build_services_pdf()
    build_trainers_pdf()
    build_workout_plans_pdf()
    build_nutrition_pdf()
    build_faq_pdf()
    print("\nAll sample PDFs generated successfully in the 'data/' directory.")
