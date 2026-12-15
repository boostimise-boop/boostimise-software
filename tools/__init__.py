"""The pages of the app: the Photo Enhancer, and the account's Dashboard and Plans.

Each is a QWidget page built by `factory` ("module:callable") the first time its sidebar button is
clicked; after that it keeps running while another page is open. A page may have:

  busy_changed = Signal(bool)  the sidebar shows a dot while the page is working
  is_busy() -> bool            asked before quitting, so a running job isn't cut off silently
                               (a plain bool attribute works too)
  page_shown() / page_hidden() called when the user switches to / away from the page
  closeEvent()                 called when the app quits: save settings, stop workers
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    key: str
    title: str
    section: str
    icon: str
    description: str
    factory: str
    in_sidebar: bool = True


TOOLS = [
    Tool("photo_enhancer", "Photo Enhancer", "AI Enhance", "sparkles",
         "Enhance and upscale photos with AI (2x / 4x, face and photo restoration) on this PC's graphics card.",
         "tools.photo_enhancer.page:PhotoEnhancerPage"),
    Tool("dashboard", "Dashboard", "Account", "layout-dashboard",
         "Your enhancements today, this week and this month, your plan and history - updated live.",
         "tools.account.dashboard:DashboardPage"),
    Tool("plans", "Plans", "Account", "crown",
         "The free account and the paid plans; request a plan here.",
         "tools.account.plans:PlansPage"),
]
