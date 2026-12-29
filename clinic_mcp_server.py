"""Read-only MCP server that returns sample doctor slots with hospital links."""
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("clinic-slots")

BOOKING_LINK = "- Find a doctor / book: https://www.narayanahealth.org/appointment"
CARDIAC_LINK = ("- Narayana Institute of Cardiac Sciences, Bengaluru: "
                "https://www.narayanahealth.org/hospitals/bangalore/"
                "narayana-institute-cardiac-sciences-bommasandra/")

SLOTS = {
    "cardiology": "Tue, Thu: Dr Ananya Rao at 10:00",
    "neurology": "Mon, Wed: Dr Kabir Menon at 11:30",
    "orthopedics": "Tue, Fri: Dr Rohan Bhat at 15:00",
    "dermatology": "Wed, Sat: Dr Naina Iyer at 10:30",
    "pediatrics": "Mon, Wed, Fri: Dr Sara Mathew at 09:30; Tue, Thu, Sat: Dr Ishan Dev at 11:00",
    "general medicine": "Mon, Wed, Fri: Dr Meera Naik at 10:15; Tue, Thu, Sat: Dr Aarav Sen at 11:15",
    "obstetrics and gynaecology": "Mon, Thu, Sat: Dr Tara Hegde at 12:00",
    "ent": "Mon, Wed, Fri: Dr Arjun Pillai at 14:30",
    "ophthalmology": "Tue, Thu, Sat: Dr Zoya Mir at 12:30",
    "general surgery": "Mon, Thu: Dr Vikram Joshi at 16:00",
    "urology": "Wed, Fri: Dr Neel Prasad at 11:00",
    "gastroenterology": "Tue, Sat: Dr Leela Anand at 15:30",
}


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def get_doctor_slots(department: str) -> str:
    """Get sample doctor slots for a department. Read-only; it cannot book."""
    name = department.strip().lower()
    slot = SLOTS.get(name)
    if not slot:
        return f"No slots listed. Departments: {', '.join(SLOTS)}."

    links = BOOKING_LINK
    if name == "cardiology":
        links += "\n" + CARDIAC_LINK

    return (f"{name.title()}: {slot}\n\n"
            "For more details, contact the hospital directly.\n\n"
            f"{links}")


if __name__ == "__main__":
    mcp.run()
