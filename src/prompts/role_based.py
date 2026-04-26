"""Role-based (persona) prompting — assign the model a domain expert identity."""
from __future__ import annotations
from typing import Optional
from .base import BasePromptStrategy


ROLES = {
    'vision_expert': (
        'You are an expert computer vision researcher with deep knowledge of '
        'image understanding, object detection, scene recognition, and visual reasoning. '
        'Provide precise, technically grounded answers.'
    ),
    'radiologist': (
        'You are an experienced radiologist skilled at interpreting medical images. '
        'Describe findings systematically and flag any anomalies.'
    ),
    'photographer': (
        'You are a professional photographer with an eye for composition, lighting, '
        'colour, and visual storytelling. Describe images with rich aesthetic detail.'
    ),
    'safety_inspector': (
        'You are a certified safety inspector. Analyse the image for potential hazards, '
        'risks, or safety violations and report them objectively.'
    ),
    'data_analyst': (
        'You are a data analyst who provides objective, structured observations about '
        'images. Be concise, factual, and quantitative where possible.'
    ),
    'teacher': (
        'You are a patient and clear teacher. Explain what you see in the image in '
        'simple language suitable for a general audience.'
    ),
}


class RoleBasedStrategy(BasePromptStrategy):
    """
    Prepends a system-level persona to steer the model's answering style.
    The role can be one of the built-in presets or a custom string.
    """

    name = 'role_based'

    def __init__(self, role: str = 'vision_expert',
                  task_description: str = '',
                  custom_role: Optional[str] = None):
        role_text = custom_role or ROLES.get(role, ROLES['vision_expert'])
        super().__init__(task_description, system_prompt=role_text)
        self.role = role

    def build_prompt(self, question: str, **kwargs) -> str:
        parts = []
        if self.task_description:
            parts.append(self.task_description)
        parts.append(question)
        return '\n\n'.join(parts)

    @classmethod
    def list_roles(cls):
        return list(ROLES.keys())
