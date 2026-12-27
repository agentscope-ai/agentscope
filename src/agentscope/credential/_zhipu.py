# -*- coding: utf-8 -*-
"""The Zhipu (GLM) credential."""
from typing import Literal, Type, TYPE_CHECKING

from pydantic import ConfigDict, Field, SecretStr

from ._base import CredentialBase

if TYPE_CHECKING:
    from ..model import ChatModelBase

_ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"


class ZhipuCredential(CredentialBase):
    """The Zhipu AI (BigModel) credential model."""

    model_config = ConfigDict(
        title="Zhipu AI API",
    )

    type: Literal["zhipu_credential"] = "zhipu_credential"
    """The credential type."""

    api_key: SecretStr = Field(
        description="The Zhipu AI API key.",
    )
    """The API key."""

    base_url: str = Field(
        default=_ZHIPU_BASE_URL,
        description=(
            "The base URL for the Zhipu AI API. It defaults to the public "
            "BigModel Open Platform endpoint and can be overridden for "
            "deployments behind a gateway."
        ),
    )
    """The base URL for the Zhipu AI API."""

    @classmethod
    def get_chat_model_class(cls) -> Type["ChatModelBase"]:
        """Return the ZhipuChatModel class."""
        from ..model import ZhipuChatModel

        return ZhipuChatModel
