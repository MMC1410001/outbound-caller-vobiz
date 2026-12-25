"""
Create or update the LiveKit outbound SIP trunk with Vobiz credentials.
Aligns with Part 3 of the LiveKit + Vobiz Integration Guide.
"""
import argparse
import asyncio
import os
from dotenv import load_dotenv
from livekit import api
from livekit.protocol.sip import (
    CreateSIPOutboundTrunkRequest,
    SIPOutboundTrunkInfo,
    ListSIPOutboundTrunkRequest,
)

load_dotenv(".env")


async def list_trunks():
    """List outbound trunks and print their IDs (for .env OUTBOUND_TRUNK_ID)."""
    lkapi = api.LiveKitAPI()
    try:
        resp = await lkapi.sip.list_outbound_trunk(ListSIPOutboundTrunkRequest())
        if not resp.items:
            print("No outbound trunks found. Create one with: python setup_trunk.py --create")
            return
        print("Outbound trunks:")
        for t in resp.items:
            print(f"  {t.sip_trunk_id}  name={t.name!r}  address={t.address!r}")
        print("\nAdd one of the sip_trunk_id values to .env as OUTBOUND_TRUNK_ID=ST_...")
    finally:
        try:
            await lkapi.aclose()
            # Allow time for cleanup to complete before event loop closes
            await asyncio.sleep(0.1)
        except Exception as e:
            print(f"Warning during cleanup: {e}")


async def create_trunk():
    """Create a new outbound trunk from .env and print the new trunk ID."""
    address = os.getenv("VOBIZ_SIP_DOMAIN")
    username = os.getenv("VOBIZ_USERNAME")
    password = os.getenv("VOBIZ_PASSWORD")
    number = os.getenv("VOBIZ_OUTBOUND_NUMBER")
    name = os.getenv("VOBIZ_TRUNK_NAME", "Vobiz Outbound")

    if not address or not username or not password:
        print("Error: Set VOBIZ_SIP_DOMAIN, VOBIZ_USERNAME, VOBIZ_PASSWORD in .env")
        return

    lkapi = api.LiveKitAPI()
    try:
        trunk_info = SIPOutboundTrunkInfo(
            name=name,
            address=address,
            auth_username=username,
            auth_password=password,
            numbers=[number] if number else [],
        )
        created = await lkapi.sip.create_outbound_trunk(
            CreateSIPOutboundTrunkRequest(trunk=trunk_info)
        )
        print(f"\n✅ Outbound trunk created: {created.sip_trunk_id}")
        print(f"   name={created.name!r}  address={created.address!r}")
        print("\nAdd to .env:")
        print(f"   OUTBOUND_TRUNK_ID={created.sip_trunk_id}")
    except Exception as e:
        print(f"\n❌ Failed to create trunk: {e}")
    finally:
        try:
            await lkapi.aclose()
            # Allow time for cleanup to complete before event loop closes
            await asyncio.sleep(0.1)
        except Exception as e:
            print(f"Warning during cleanup: {e}")


async def update_trunk():
    """Update an existing trunk's Vobiz credentials (default action)."""
    trunk_id = os.getenv("OUTBOUND_TRUNK_ID")
    address = os.getenv("VOBIZ_SIP_DOMAIN")
    username = os.getenv("VOBIZ_USERNAME")
    password = os.getenv("VOBIZ_PASSWORD")
    number = os.getenv("VOBIZ_OUTBOUND_NUMBER")

    if not trunk_id:
        print("Error: OUTBOUND_TRUNK_ID not found in .env")
        print("Create a trunk first: python setup_trunk.py --create")
        print("Or list trunks: python setup_trunk.py --list")
        return

    print(f"Updating SIP Trunk: {trunk_id}")
    print(f"  Address: {address}")
    print(f"  Username: {username}")
    print(f"  Numbers: [{number}]")

    lkapi = api.LiveKitAPI()
    try:
        await lkapi.sip.update_outbound_trunk_fields(
            trunk_id,
            address=address,
            auth_username=username,
            auth_password=password,
            numbers=[number] if number else [],
        )
        print("\n✅ SIP Trunk updated successfully!")
        print("The 'max auth retry attempts' error should be resolved now.")
    except Exception as e:
        print(f"\n❌ Failed to update trunk: {e}")
    finally:
        try:
            await lkapi.aclose()
            # Allow time for cleanup to complete before event loop closes
            await asyncio.sleep(0.1)
        except Exception as e:
            print(f"Warning during cleanup: {e}")


async def main():
    parser = argparse.ArgumentParser(
        description="Create or update LiveKit outbound SIP trunk with Vobiz credentials."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List outbound trunks and their IDs (for OUTBOUND_TRUNK_ID in .env)",
    )
    parser.add_argument(
        "--create",
        action="store_true",
        help="Create a new outbound trunk from VOBIZ_* in .env; print new trunk ID",
    )
    args = parser.parse_args()

    if args.list:
        await list_trunks()
    elif args.create:
        await create_trunk()
    else:
        await update_trunk()


if __name__ == "__main__":
    asyncio.run(main())
