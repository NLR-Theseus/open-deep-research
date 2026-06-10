import asyncio
import os
from typing import List, Dict, Any, Literal
from datetime import datetime
import io

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from tavily import AsyncTavilyClient

import aiohttp
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup 
import PyPDF2


async def fetch_pdf_content(url: str, max_length: int = 50000) -> str:
    """
    Fetch and extract text content from a PDF URL.
    """
    try:
        async with aiohttp.ClientSession() as session:
            headers = {'User-Agent': 'Mozilla/5.0 (Research Bot)'}
            async with session.get(url, headers=headers, timeout=30) as response:
                if response.status != 200:
                    return f"[Error: HTTP {response.status}]"
                
                # Check content type
                content_type = response.headers.get('Content-Type', '')
                
                # If not a PDF, try to fetch as HTML instead
                if 'pdf' not in content_type.lower():
                    print(f"  Warning: URL {url} returned {content_type}, attempting HTML extraction")
                    return await fetch_url_content(url, max_length)
                
                pdf_content = await response.read()
                
                # Verify we got actual PDF content (PDFs start with %PDF)
                if not pdf_content.startswith(b'%PDF'):
                    return f"[Error: Downloaded content is not a valid PDF file]"
                
                pdf_file = io.BytesIO(pdf_content)
                
                # Try to read PDF with error handling
                try:
                    pdf_reader = PyPDF2.PdfReader(pdf_file, strict=False)
                except Exception as pdf_error:
                    return f"[Error reading PDF structure: {pdf_error}. Attempting HTML fallback.]"
                
                # Extract text from all pages
                text_parts = []
                for page_num in range(len(pdf_reader.pages)):
                    try:
                        page = pdf_reader.pages[page_num]
                        extracted = page.extract_text()
                        if extracted:
                            text_parts.append(extracted)
                    except Exception as page_error:
                        print(f"  Warning: Error extracting page {page_num}: {page_error}")
                        continue
                
                if not text_parts:
                    return "[PDF processed but no text could be extracted]"
                
                text = '\n\n'.join(text_parts)
                return text[:max_length] if text else "[PDF extracted but no text found]"
                
    except Exception as e:
        # If PDF extraction fails completely, try HTML as fallback
        print(f"  PDF extraction failed: {e}, attempting HTML fallback")
        try:
            # Convert PDF URL to regular page URL for PubMed
            if 'pdf' in url and 'pmc/articles' in url:
                html_url = url.replace('/pdf/', '/')
                return await fetch_url_content(html_url, max_length)
        except:
            pass
        return f"[Error extracting PDF content: {e}]"


async def fetch_url_content(url: str, max_length: int = 50000) -> str:
    """
    Fetch and extract text content from a URL (HTML only, not PDFs).
    Intelligently extracts main article content while filtering out navigation and boilerplate.
    """
    try:
        async with aiohttp.ClientSession() as session:
            headers = {'User-Agent': 'Mozilla/5.0 (Research Bot)'}
            async with session.get(url, headers=headers, timeout=10) as response:
                if response.status != 200:
                    return ""
                
                content_type = response.headers.get('Content-Type', '')
                
                # Skip PDFs - use fetch_pdf_content instead
                if 'pdf' in content_type.lower():
                    return "[PDF content - use fetch_pdf_content function]"
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                # Remove script, style, and common boilerplate elements
                for element in soup(["script", "style", "nav", "header", "footer", 
                                     "aside", "iframe", "noscript"]):
                    element.decompose()
                
                # Remove elements by class/id that are commonly non-content
                for selector in [
                    'class_="jig-ncbiinpagenav"',  # NCBI navigation
                    'class_="ui-ncbiautocomplete"',  # NCBI autocomplete
                    'id="maincontent"',  # Keep this
                ]:
                    pass  # We'll handle specific extraction below
                
                # Try to find main content container (site-specific)
                article_content = None
                
                # PubMed Central - look for article content
                if 'ncbi.nlm.nih.gov' in url:
                    # Try multiple selectors for PMC article content
                    article_content = (
                        soup.find('div', class_='jig-ncbiinpagenav') or
                        soup.find('div', class_='article') or
                        soup.find('article') or
                        soup.find('div', id='article-body') or
                        soup.find('main')
                    )
                    
                    # Remove specific PMC elements we don't want
                    if article_content:
                        for unwanted in article_content.find_all(['nav', 'aside', 'div'], 
                                                                  class_=['navlinks', 'sidebar', 
                                                                         'ui-helper', 'jig-footer']):
                            unwanted.decompose()
                
                # General article extraction
                if not article_content:
                    article_content = (
                        soup.find('article') or
                        soup.find('main') or
                        soup.find('div', class_='article-body') or
                        soup.find('div', class_='content') or
                        soup.find('div', id='content') or
                        soup  # Fall back to full page
                    )
                
                # Extract text from the article content
                text = article_content.get_text(separator='\n')
                
                # Clean up the text
                lines = []
                for line in text.splitlines():
                    line = line.strip()
                    # Filter out common boilerplate phrases
                    if line and len(line) > 2:
                        # Skip common website boilerplate
                        lower_line = line.lower()
                        if any(skip in lower_line for skip in [
                            'hhs vulnerability disclosure',
                            'national library of medicine',
                            'accessibility',
                            'freedom of information act',
                            'cookie settings',
                            'privacy policy',
                            'terms and conditions',
                            'copyright',
                            'all rights reserved',
                            'skip to main content',
                            'enable javascript'
                        ]):
                            continue
                        lines.append(line)
                
                # Join and clean up excessive whitespace
                text = '\n'.join(lines)
                text = '\n'.join(line for line in text.split('\n') if line)  # Remove empty lines
                
                return text[:max_length]
    except Exception as e:
        return f"[Error fetching content: {e}]"